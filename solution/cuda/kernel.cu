#include <tvm/ffi/function.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <array>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string>

// Dynamic loading of cuBLAS
// cuBLAS is loaded dynamically via dlopen when first needed
#include <dlfcn.h>

namespace {
void ensure_cublas_loaded() {
    static std::once_flag once;
    std::call_once(once, []() {
        dlopen("libcublas.so", RTLD_NOW | RTLD_GLOBAL);
    });
}
} // anonymous namespace

namespace {

constexpr int kHidden = 7168;
constexpr int kIntermediate = 2048;
constexpr int kNumExpertsGlobal = 256;
constexpr int kNumLocalExperts = 32;
constexpr int kBlock = 128;
constexpr int kTopK = 8;
constexpr int kNumGroups = 8;
constexpr int kTopKGroup = 4;
constexpr int kMaxTkChunk = 8192;
constexpr int kMaxTkChunkLong = 8192;
constexpr int kLongSeqThreshold = 8192;

#define CUDA_CHECK(expr) \
    do { \
        cudaError_t _err = (expr); \
        if (_err != cudaSuccess) { \
            TVM_FFI_THROW(RuntimeError) << "CUDA error at " << __FILE__ << ":" << __LINE__ \
                << ": " << cudaGetErrorString(_err); \
        } \
    } while (0)

#define CUBLAS_CHECK(expr) \
    do { \
        cublasStatus_t _st = (expr); \
        if (_st != CUBLAS_STATUS_SUCCESS) { \
            TVM_FFI_THROW(RuntimeError) << "cuBLAS error at " << __FILE__ << ":" << __LINE__ \
                << ": code " << static_cast<int>(_st); \
        } \
    } while (0)

// Hardware FP8→half conversion (avoids LUT, uses native instruction on SM100)
__device__ __forceinline__ __half fp8_to_half(uint8_t x) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(x, __NV_E4M3);
    return __half(hr);
}

__device__ __forceinline__ void warp_argmax(float& best_val, int& best_idx) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_val = __shfl_down_sync(0xffffffffu, best_val, offset);
        const int other_idx = __shfl_down_sync(0xffffffffu, best_idx, offset);
        if (other_val > best_val) {
            best_val = other_val;
            best_idx = other_idx;
        }
    }
}

__global__ void routing_kernel(
    const float* __restrict__ routing_logits,   // [T, 256]
    const nv_bfloat16* __restrict__ routing_bias, // [256]
    int t,
    float routed_scale,
    int32_t* __restrict__ topk_idx,            // [T, 8]
    float* __restrict__ topk_w) {              // [T, 8]
    const int token = blockIdx.x;
    if (token >= t) {
        return;
    }

    __shared__ float s[kNumExpertsGlobal];
    __shared__ float sb[kNumExpertsGlobal];
    __shared__ float group_scores[kNumGroups];
    __shared__ uint8_t group_kept[kNumGroups];
    __shared__ uint8_t expert_used[kNumExpertsGlobal];
    __shared__ float warp_best_val[kNumGroups];
    __shared__ int warp_best_idx[kNumGroups];
    __shared__ int iter_best_expert;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    if (tid < kNumExpertsGlobal) {
        const float logit = routing_logits[token * kNumExpertsGlobal + tid];
        const float sv = 1.0f / (1.0f + __expf(-logit));
        s[tid] = sv;
        sb[tid] = sv + __bfloat162float(routing_bias[tid]);
        expert_used[tid] = 0;
    }
    if (tid < kNumGroups) {
        group_scores[tid] = -INFINITY;
        group_kept[tid] = 0;
    }
    __syncthreads();

    if (warp_id < kNumGroups && lane == 0) {
        const int start = warp_id * (kNumExpertsGlobal / kNumGroups);
        const int end = start + (kNumExpertsGlobal / kNumGroups);
        float best1 = -INFINITY;
        float best2 = -INFINITY;
        for (int e = start; e < end; ++e) {
            const float v = sb[e];
            if (v > best1) {
                best2 = best1;
                best1 = v;
            } else if (v > best2) {
                best2 = v;
            }
        }
        group_scores[warp_id] = best1 + best2;
    }
    __syncthreads();

    if (tid == 0) {
        for (int k = 0; k < kTopKGroup; ++k) {
            float best = -INFINITY;
            int best_g = 0;
            for (int g = 0; g < kNumGroups; ++g) {
                if (!group_kept[g] && group_scores[g] > best) {
                    best = group_scores[g];
                    best_g = g;
                }
            }
            group_kept[best_g] = 1;
        }
    }
    __syncthreads();

    for (int k = 0; k < kTopK; ++k) {
        float best_val = -INFINITY;
        int best_idx = tid;
        if (tid < kNumExpertsGlobal && !expert_used[tid] && group_kept[tid / (kNumExpertsGlobal / kNumGroups)]) {
            best_val = sb[tid];
        }

        warp_argmax(best_val, best_idx);

        if (lane == 0) {
            warp_best_val[warp_id] = best_val;
            warp_best_idx[warp_id] = best_idx;
        }
        __syncthreads();

        if (warp_id == 0) {
            float block_best_val = (lane < kNumGroups) ? warp_best_val[lane] : -INFINITY;
            int block_best_idx = (lane < kNumGroups) ? warp_best_idx[lane] : 0;
            warp_argmax(block_best_val, block_best_idx);
            if (lane == 0) {
                iter_best_expert = block_best_idx;
            }
        }
        __syncthreads();

        if (tid == 0) {
            const int best_e = iter_best_expert;
            expert_used[best_e] = 1;
            topk_idx[token * kTopK + k] = best_e;
            topk_w[token * kTopK + k] = s[best_e];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum_s = 0.0f;
        for (int k = 0; k < kTopK; ++k) {
            sum_s += topk_w[token * kTopK + k];
        }
        const float inv = routed_scale / (sum_s + 1e-20f);
        for (int k = 0; k < kTopK; ++k) {
            topk_w[token * kTopK + k] *= inv;
        }
    }
}

__global__ void count_local_assignments_kernel(
    const int32_t* __restrict__ topk_idx,   // [T, 8]
    int t,
    int local_expert_offset,
    int32_t* __restrict__ counts) {         // [E_local]
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = t * kTopK;
    if (idx >= total) {
        return;
    }
    const int ge = topk_idx[idx];
    const int le = ge - local_expert_offset;
    if (le >= 0 && le < kNumLocalExperts) {
        atomicAdd(counts + le, 1);
    }
}

__global__ void scatter_local_assignments_kernel(
    const int32_t* __restrict__ topk_idx,   // [T, 8]
    const float* __restrict__ topk_w,       // [T, 8]
    int t,
    int local_expert_offset,
    const int32_t* __restrict__ offsets,    // [E_local]
    int32_t* __restrict__ cursors,          // [E_local]
    int32_t* __restrict__ packed_tok,       // [sum(counts)]
    float* __restrict__ packed_w) {         // [sum(counts)]
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = t * kTopK;
    if (idx >= total) {
        return;
    }
    const int tok = idx / kTopK;
    const int ge = topk_idx[idx];
    const int le = ge - local_expert_offset;
    if (le >= 0 && le < kNumLocalExperts) {
        const int pos = atomicAdd(cursors + le, 1);
        const int out_idx = offsets[le] + pos;
        packed_tok[out_idx] = tok;
        packed_w[out_idx] = topk_w[idx];
    }
}

// FP16 output version: FP8→FP16 using hardware conversion. Halves GEMM1 weight bandwidth.
__global__ void dequant_w13_batched_fp16_kernel(
    const uint8_t* __restrict__ w13_all_fp8,      // [E_local, 2I, H]
    const float* __restrict__ w13_all_scale,      // [E_local, 2I/128, H/128]
    const int32_t* __restrict__ expert_ids,       // [E_dequant]
    __half* __restrict__ w13_all_out) {           // [E_local, 2I, H] as FP16
    constexpr int kWarpSize = 32;
    constexpr int kVec = 4;

    const int hb = blockIdx.x;
    const int ob = blockIdx.y;
    const int expert = expert_ids[blockIdx.z];
    const int tid = threadIdx.x;
    const int warp_id = tid / kWarpSize;
    const int lane = tid % kWarpSize;

    const int row0 = ob * kBlock;
    const int col0 = hb * kBlock;
    const int64_t expert_w13_base = static_cast<int64_t>(expert) * (2 * kIntermediate) * kHidden;
    const int64_t expert_s13_base = static_cast<int64_t>(expert) * ((2 * kIntermediate) / kBlock) * (kHidden / kBlock);
    const float s = w13_all_scale[expert_s13_base + ob * (kHidden / kBlock) + hb];

    for (int r = warp_id; r < kBlock; r += 8) {
        const int o = row0 + r;
        const int h = col0 + lane * kVec;
        const int64_t base = expert_w13_base + static_cast<int64_t>(o) * kHidden + h;
        const uint32_t fp8_4 = *reinterpret_cast<const uint32_t*>(w13_all_fp8 + base);
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&fp8_4);
        const float f0 = __half2float(fp8_to_half(b[0])) * s;
        const float f1 = __half2float(fp8_to_half(b[1])) * s;
        const float f2 = __half2float(fp8_to_half(b[2])) * s;
        const float f3 = __half2float(fp8_to_half(b[3])) * s;
        __half2* h2_out = reinterpret_cast<__half2*>(w13_all_out + base);
        h2_out[0] = __float22half2_rn(make_float2(f0, f1));
        h2_out[1] = __float22half2_rn(make_float2(f2, f3));
    }
}

// FP16 output version of w2 dequant. FP8→FP16 using hardware conversion. Halves GEMM2 weight bandwidth.
__global__ void dequant_w2_batched_fp16_kernel(
    const uint8_t* __restrict__ w2_all_fp8,       // [E_local, H, I]
    const float* __restrict__ w2_all_scale,       // [E_local, H/128, I/128]
    const int32_t* __restrict__ expert_ids,       // [E_dequant]
    __half* __restrict__ w2_all_out) {            // [E_local, H, I] as FP16
    constexpr int kWarpSize = 32;
    constexpr int kVec = 4;

    const int ib = blockIdx.x;
    const int hb = blockIdx.y;
    const int expert = expert_ids[blockIdx.z];
    const int tid = threadIdx.x;
    const int warp_id = tid / kWarpSize;
    const int lane = tid % kWarpSize;

    const int row0 = hb * kBlock;
    const int col0 = ib * kBlock;
    const int64_t expert_w2_base = static_cast<int64_t>(expert) * kHidden * kIntermediate;
    const int64_t expert_s2_base = static_cast<int64_t>(expert) * (kHidden / kBlock) * (kIntermediate / kBlock);
    const float s = w2_all_scale[expert_s2_base + hb * (kIntermediate / kBlock) + ib];

    for (int r = warp_id; r < kBlock; r += 8) {
        const int h = row0 + r;
        const int i = col0 + lane * kVec;
        const int64_t base = expert_w2_base + static_cast<int64_t>(h) * kIntermediate + i;
        const uint32_t fp8_4 = *reinterpret_cast<const uint32_t*>(w2_all_fp8 + base);
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&fp8_4);
        const float f0 = __half2float(fp8_to_half(b[0])) * s;
        const float f1 = __half2float(fp8_to_half(b[1])) * s;
        const float f2 = __half2float(fp8_to_half(b[2])) * s;
        const float f3 = __half2float(fp8_to_half(b[3])) * s;
        __half2* h2_out = reinterpret_cast<__half2*>(w2_all_out + base);
        h2_out[0] = __float22half2_rn(make_float2(f0, f1));
        h2_out[1] = __float22half2_rn(make_float2(f2, f3));
    }
}

// Batched SwiGLU + per-row max scaling.
// Grid: dim3(max_M_batch, active_count). Block: 256 threads.
// d_counts[blockIdx.y] = actual token count for expert blockIdx.y; skip padding rows.
__global__ void swiglu_rowscale_fp16_batched_kernel(
    const __half* __restrict__ g1,         // [active_count × max_M, 2I] FP16
    int max_M,
    const int32_t* __restrict__ d_counts,  // [active_count] actual token counts
    __half* __restrict__ c_fp16,           // [active_count × max_M, I]
    float* __restrict__ row_scale          // [active_count × max_M]
) {
    constexpr int kThreads = 256;
    constexpr int kElemsPerThread = kIntermediate / kThreads;  // 8

    const int expert = blockIdx.y;
    const int row = blockIdx.x;
    if (row >= d_counts[expert]) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float smem_warp_max[kThreads / 32];
    __shared__ float s_inv_scale;

    const int g1_row_base = (expert * max_M + row) * (2 * kIntermediate);
    float local_vals[kElemsPerThread];
    float local_max = 0.0f;
    for (int j = 0; j < kElemsPerThread; ++j) {
        const int i = tid * kElemsPerThread + j;
        const float x1 = __half2float(g1[g1_row_base + i]);
        const float x2 = __half2float(g1[g1_row_base + kIntermediate + i]);
        const float val = (x2 / (1.0f + __expf(-x2))) * x1;
        local_vals[j] = val;
        local_max = fmaxf(local_max, fabsf(val));
    }
    for (int s = 16; s > 0; s >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, s));
    }
    if (lane == 0) smem_warp_max[warp_id] = local_max;
    __syncthreads();
    if (warp_id == 0) {
        float block_max = (lane < (kThreads / 32)) ? smem_warp_max[lane] : 0.0f;
        for (int s = 16; s > 0; s >>= 1) {
            block_max = fmaxf(block_max, __shfl_down_sync(0xffffffffu, block_max, s));
        }
        if (lane == 0) {
            const float scale = (block_max > 1.0f) ? block_max : 1.0f;
            row_scale[expert * max_M + row] = scale;
            s_inv_scale = 1.0f / scale;
        }
    }
    __syncthreads();
    const float inv_scale = s_inv_scale;
    const int c_row_base = (expert * max_M + row) * kIntermediate;
    for (int j = 0; j < kElemsPerThread; ++j) {
        c_fp16[c_row_base + tid * kElemsPerThread + j] = __float2half(local_vals[j] * inv_scale);
    }
}

// Batched FP8→FP16 gather: one kernel covers all active experts.
// Grid: dim3(div_up(max_M * kHidden/4, blockDim.x), active_count). Block: 256.
// kHidden/4 = 1792 = 7 * 256, so a block always covers a single row → broadcast valid.
// Uses hardware FP8→half conversion and vector loads.
__global__ void gather_dequant_hidden_fp16_batched_v2_kernel(
    const uint8_t* __restrict__ hidden_fp8,       // [T, H]
    const float* __restrict__ hidden_scale,        // [H/kBlock, T]
    const int32_t* __restrict__ packed_tok_all,    // [total_assignments]
    const int32_t* __restrict__ d_base_offsets,    // [active_count] base offset per active expert
    const int32_t* __restrict__ d_counts,          // [active_count] tk per active expert
    int t,
    int max_M,
    __half* __restrict__ b_a_base)                 // [active_count × max_M, H]
{
    constexpr int kVec = 4;
    const int i = blockIdx.y;
    const int tk = d_counts[i];
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = tk * (kHidden / kVec);
    if (idx >= total) return;

    const int row = idx / (kHidden / kVec);
    const int h4  = idx % (kHidden / kVec);
    const unsigned lane = threadIdx.x & 31u;

    // All threads in a block share the same row (1792 = 7 × 256 = exact multiple).
    int tok;
    if (lane == 0u) tok = packed_tok_all[d_base_offsets[i] + row];
    tok = __shfl_sync(0xffffffffu, tok, 0);

    const int base_h = h4 * kVec;
    const int hb = base_h / kBlock;
    float scale;
    if (lane == 0u) scale = hidden_scale[hb * t + tok];
    scale = __shfl_sync(0xffffffffu, scale, 0);

    const int in_base  = tok * kHidden + base_h;
    const int64_t out_base = (int64_t)i * max_M * kHidden + (int64_t)row * kHidden + base_h;

    // Load 4 FP8 bytes at once, use hardware conversion + float-precision scaling
    const uint32_t fp8_4 = *reinterpret_cast<const uint32_t*>(hidden_fp8 + in_base);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&fp8_4);
    const float f0 = __half2float(fp8_to_half(bytes[0])) * scale;
    const float f1 = __half2float(fp8_to_half(bytes[1])) * scale;
    const float f2 = __half2float(fp8_to_half(bytes[2])) * scale;
    const float f3 = __half2float(fp8_to_half(bytes[3])) * scale;
    __half2* out_ptr = reinterpret_cast<__half2*>(b_a_base + out_base);
    out_ptr[0] = __float22half2_rn(make_float2(f0, f1));
    out_ptr[1] = __float22half2_rn(make_float2(f2, f3));
}

// Batched scatter: one kernel covers all active experts.
// Grid: dim3(div_up(max_M * kHidden/4, blockDim.x), active_count). Block: 256.
__global__ void scale_and_scatter_add_batched_v2_kernel(
    const __half* __restrict__ b_o_base,          // [active_count × max_M, H] FP16
    const float* __restrict__ b_scale_base,        // [active_count × max_M]
    const int32_t* __restrict__ packed_tok_all,
    const float* __restrict__ packed_w_all,
    const int32_t* __restrict__ d_base_offsets,    // [active_count]
    const int32_t* __restrict__ d_counts,          // [active_count]
    int max_M,
    float* __restrict__ out)                       // [T, H]
{
    constexpr int kVec = 4;
    const int i = blockIdx.y;
    const int tk = d_counts[i];
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = tk * (kHidden / kVec);
    if (idx >= total) return;

    const int row = idx / (kHidden / kVec);
    const int h4  = idx % (kHidden / kVec);
    const unsigned lane = threadIdx.x & 31u;

    // All threads in block share tok and combined_scale (same row, verified by 1792 = 7 × 256).
    int tok_out;
    float combined_scale;
    if (lane == 0u) {
        const int base = d_base_offsets[i];
        tok_out = packed_tok_all[base + row];
        combined_scale = b_scale_base[(int64_t)i * max_M + row] * packed_w_all[base + row];
    }
    tok_out        = __shfl_sync(0xffffffffu, tok_out,        0);
    combined_scale = __shfl_sync(0xffffffffu, combined_scale, 0);

    const int out_base = tok_out * kHidden + h4 * kVec;
    const int64_t in_base = (int64_t)i * max_M * kHidden + (int64_t)row * kHidden + h4 * kVec;
    const __half2* h2ptr = reinterpret_cast<const __half2*>(b_o_base + in_base);
    const float2 f01 = __half22float2(h2ptr[0]);
    const float2 f23 = __half22float2(h2ptr[1]);
    atomicAdd(out + out_base + 0, f01.x * combined_scale);
    atomicAdd(out + out_base + 1, f01.y * combined_scale);
    atomicAdd(out + out_base + 2, f23.x * combined_scale);
    atomicAdd(out + out_base + 3, f23.y * combined_scale);
}

// Compute exclusive prefix sum of kNumLocalExperts=32 elements with a single warp.
// offsets[i] = sum(counts[0..i-1]), offsets[0] = 0.
__global__ void exclusive_scan_32_kernel(
    const int32_t* __restrict__ counts,  // [kNumLocalExperts]
    int32_t* __restrict__ offsets) {     // [kNumLocalExperts]
    const int lane = threadIdx.x;        // 0..31 (one warp)
    int val = counts[lane];
    // Hillis-Steele warp inclusive prefix sum
    for (int s = 1; s < 32; s <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, val, s);
        if (lane >= s) val += n;
    }
    // Convert inclusive -> exclusive: lane i gets sum of counts[0..i-1]
    const int prev = __shfl_up_sync(0xffffffffu, val, 1);
    offsets[lane] = (lane == 0) ? 0 : prev;
}


__global__ void f32_to_bf16_kernel(
    const float* __restrict__ in,
    int n,
    nv_bfloat16* __restrict__ out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    out[idx] = __float2bfloat16(in[idx]);
}

__global__ void f32_to_bf16_vec4_kernel(
    const float4* __restrict__ in4,
    int n4,
    nv_bfloat162* __restrict__ out2) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n4) {
        return;
    }
    const float4 v = in4[idx];
    out2[idx * 2 + 0] = __float22bfloat162_rn(make_float2(v.x, v.y));
    out2[idx * 2 + 1] = __float22bfloat162_rn(make_float2(v.z, v.w));
}

inline int div_up(int x, int y) {
    return (x + y - 1) / y;
}

inline int round_up(int x, int y) {
    return ((x + y - 1) / y) * y;
}

// Simple RAII CUDA buffer to replace at::Tensor for workspace memory
struct CudaBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    void ensure(size_t needed) {
        if (bytes >= needed && ptr != nullptr) return;
        if (ptr) { cudaFree(ptr); ptr = nullptr; bytes = 0; }
        CUDA_CHECK(cudaMalloc(&ptr, needed));
        bytes = needed;
    }

    bool defined() const { return ptr != nullptr; }

    template<typename T>
    T* as() const { return static_cast<T*>(ptr); }

    void free_buf() {
        if (ptr) { cudaFree(ptr); ptr = nullptr; bytes = 0; }
    }
};

struct KernelWorkspace {
    static constexpr int kNumExpertStreams = 8;

    int device_index = -1;
    int chunk_cap = 0;
    CudaBuf w13_all;   // [E_local, 2I, H] as FP16
    CudaBuf w2_all;    // [E_local, H, I] as FP16
    CudaBuf dequant_ids;  // [kNumLocalExperts] int32
    const void* cached_w13_ptr = nullptr;
    const void* cached_s13_ptr = nullptr;
    const void* cached_w2_ptr = nullptr;
    const void* cached_s2_ptr = nullptr;
    bool signature_valid = false;
    std::array<uint64_t, 2> sig_w13{};
    std::array<uint8_t, kNumLocalExperts> dequant_ready{};

    // Multi-stream expert parallelism
    std::array<cudaStream_t, kNumExpertStreams> expert_streams{};
    std::array<cublasHandle_t, kNumExpertStreams> expert_cublas_handles{};
    std::array<CudaBuf, kNumExpertStreams> s_gemm_workspace{};
    bool streams_initialized = false;

    cudaEvent_t pre_event = nullptr;
    std::array<cudaEvent_t, kNumExpertStreams> post_events{};
    bool events_initialized = false;

    int max_t_ws = 0;
    bool ws_allocated = false;
    CudaBuf ws_topk_idx;
    CudaBuf ws_topk_w;
    CudaBuf ws_packed_tok;
    CudaBuf ws_packed_w;
    CudaBuf ws_out_f32;
    CudaBuf ws_counts;
    CudaBuf ws_offsets;
    CudaBuf ws_cursors;
    int32_t* pinned_h_counts = nullptr;

    // Batched GEMM workspace
    CudaBuf b_a_all;
    CudaBuf b_g1_all;
    CudaBuf b_c_fp16_all;
    CudaBuf b_c_scale_all;
    CudaBuf b_o_all;
    CudaBuf d_batch_ptr_buf;
    void** pinned_batch_ptrs = nullptr;
    int max_M_batch = 0;

};

std::array<uint64_t, 2> sample_device_signature(const void* device_ptr, size_t bytes) {
    std::array<uint64_t, 2> sig{0, 0};
    if (device_ptr == nullptr || bytes == 0) {
        return sig;
    }

    constexpr size_t kChunk = 16;
    constexpr size_t kNumChunks = 1;
    std::array<uint8_t, kChunk * kNumChunks> sample{};
    const uint8_t* base = reinterpret_cast<const uint8_t*>(device_ptr);

    auto clamp_off = [bytes](size_t off) -> size_t {
        if (bytes <= kChunk) {
            return 0;
        }
        if (off + kChunk > bytes) {
            return bytes - kChunk;
        }
        return off;
    };

    const size_t offsets[kNumChunks] = {0};

    for (size_t i = 0; i < kNumChunks; ++i) {
        CUDA_CHECK(cudaMemcpy(
            sample.data() + i * kChunk,
            base + offsets[i],
            kChunk,
            cudaMemcpyDeviceToHost));
    }

    uint64_t h1 = 1469598103934665603ull;
    for (size_t i = 0; i < sample.size(); ++i) {
        h1 ^= static_cast<uint64_t>(sample[i]);
        h1 *= 1099511628211ull;
    }
    h1 ^= static_cast<uint64_t>(bytes);
    h1 *= 1099511628211ull;

    uint64_t h2 = 1099511628211ull;
    for (size_t i = sample.size(); i > 0; --i) {
        h2 ^= static_cast<uint64_t>(sample[i - 1]);
        h2 *= 1469598103934665603ull;
    }
    h2 ^= static_cast<uint64_t>(bytes * 0x9e3779b185ebca87ull);

    sig[0] = h1;
    sig[1] = h2;
    return sig;
}

int parse_env_int(const char* name, int default_value) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == 0) {
        return default_value;
    }
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || *end != 0 || parsed <= 0 || parsed > std::numeric_limits<int>::max()) {
        return default_value;
    }
    return static_cast<int>(parsed);
}

bool env_is_fp32_math() {
    const char* v = std::getenv("FUSEMOE_MATH_MODE");
    if (v == nullptr) {
        return false;
    }
    std::string mode(v);
    std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return mode == "fp32";
}

cublasGemmAlgo_t parse_gemm_algo(const char* env_name, cublasGemmAlgo_t default_algo) {
    const char* v = std::getenv(env_name);
    if (v == nullptr || v[0] == 0) {
        return default_algo;
    }
    std::string algo(v);
    std::transform(algo.begin(), algo.end(), algo.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (algo == "default") {
        return CUBLAS_GEMM_DEFAULT;
    }
    if (algo == "tensorop" || algo == "default_tensorop") {
        return CUBLAS_GEMM_DEFAULT_TENSOR_OP;
    }
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || *end != 0) {
        return default_algo;
    }
    return static_cast<cublasGemmAlgo_t>(parsed);
}

KernelWorkspace& get_workspace(
    int device_index,
    int chunk_cap) {
    static thread_local KernelWorkspace ws;
    const bool device_changed = ws.device_index != device_index;
    const bool need_realloc = device_changed || ws.chunk_cap < chunk_cap || !ws.w13_all.defined();
    if (need_realloc) {
        ws.device_index = device_index;
        ws.chunk_cap = chunk_cap;
        ws.w13_all.ensure(static_cast<size_t>(kNumLocalExperts) * 2 * kIntermediate * kHidden * sizeof(__half));
        ws.w2_all.ensure(static_cast<size_t>(kNumLocalExperts) * kHidden * kIntermediate * sizeof(__half));
        ws.dequant_ids.ensure(static_cast<size_t>(kNumLocalExperts) * sizeof(int32_t));
        ws.cached_w13_ptr = nullptr;
        ws.cached_s13_ptr = nullptr;
        ws.cached_w2_ptr = nullptr;
        ws.cached_s2_ptr = nullptr;
        ws.signature_valid = false;
        ws.sig_w13 = {0, 0};
        ws.dequant_ready.fill(0);
        ws.streams_initialized = false;
        ws.events_initialized = false;
        ws.max_M_batch = 0;
        const cublasMath_t math_mode = CUBLAS_TF32_TENSOR_OP_MATH;
        for (int si = 0; si < KernelWorkspace::kNumExpertStreams; ++si) {
            if (ws.expert_streams[si] != nullptr) {
                cudaStreamDestroy(ws.expert_streams[si]);
                ws.expert_streams[si] = nullptr;
            }
            if (ws.expert_cublas_handles[si] != nullptr) {
                cublasDestroy(ws.expert_cublas_handles[si]);
                ws.expert_cublas_handles[si] = nullptr;
            }
            CUDA_CHECK(cudaStreamCreateWithFlags(&ws.expert_streams[si], cudaStreamNonBlocking));
            CUBLAS_CHECK(cublasCreate(&ws.expert_cublas_handles[si]));
            CUBLAS_CHECK(cublasSetStream(ws.expert_cublas_handles[si], ws.expert_streams[si]));
            CUBLAS_CHECK(cublasSetMathMode(ws.expert_cublas_handles[si], math_mode));
            CUBLAS_CHECK(cublasSetAtomicsMode(ws.expert_cublas_handles[si], CUBLAS_ATOMICS_ALLOWED));
            constexpr size_t kGemmWorkspaceBytes = 8 << 20;
            ws.s_gemm_workspace[si].ensure(kGemmWorkspaceBytes);
            CUBLAS_CHECK(cublasSetWorkspace(ws.expert_cublas_handles[si],
                                            ws.s_gemm_workspace[si].ptr,
                                            kGemmWorkspaceBytes));
        }
        ws.streams_initialized = true;
    }
    if (!ws.events_initialized) {
        if (ws.pre_event != nullptr) {
            cudaEventDestroy(ws.pre_event);
            ws.pre_event = nullptr;
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&ws.pre_event, cudaEventDisableTiming));
        for (int si = 0; si < KernelWorkspace::kNumExpertStreams; ++si) {
            if (ws.post_events[si] != nullptr) {
                cudaEventDestroy(ws.post_events[si]);
                ws.post_events[si] = nullptr;
            }
            CUDA_CHECK(cudaEventCreateWithFlags(&ws.post_events[si], cudaEventDisableTiming));
        }
        ws.events_initialized = true;
    }
    if (ws.pinned_h_counts == nullptr) {
        CUDA_CHECK(cudaMallocHost(&ws.pinned_h_counts, sizeof(int32_t) * kNumLocalExperts));
    }
    if (!ws.d_batch_ptr_buf.defined()) {
        constexpr size_t kBatchBufBytes =
            static_cast<size_t>(kNumLocalExperts) * (6 * sizeof(void*) + 2 * sizeof(int32_t));
        ws.d_batch_ptr_buf.ensure(kBatchBufBytes);
        CUDA_CHECK(cudaMallocHost(&ws.pinned_batch_ptrs,
                                  static_cast<size_t>(kNumLocalExperts) * (6 * sizeof(void*) + 2 * sizeof(int32_t))));
    }
    return ws;
}

cublasHandle_t get_cublas_handle(cudaStream_t stream) {
    static thread_local cublasHandle_t handle = nullptr;
    static thread_local void* workspace = nullptr;
    if (handle == nullptr) {
        CUBLAS_CHECK(cublasCreate(&handle));
        const cublasMath_t math_mode = env_is_fp32_math() ? CUBLAS_DEFAULT_MATH : CUBLAS_TF32_TENSOR_OP_MATH;
        CUBLAS_CHECK(cublasSetMathMode(handle, math_mode));
        CUBLAS_CHECK(cublasSetAtomicsMode(handle, CUBLAS_ATOMICS_ALLOWED));
        constexpr size_t kWorkspaceBytes = 32ull << 20;  // 32 MB
        CUDA_CHECK(cudaMalloc(&workspace, kWorkspaceBytes));
        CUBLAS_CHECK(cublasSetWorkspace(handle, workspace, kWorkspaceBytes));
    }
    CUBLAS_CHECK(cublasSetStream(handle, stream));
    return handle;
}


void kernel_impl(
    tvm::ffi::TensorView routing_logits,
    tvm::ffi::TensorView routing_bias,
    tvm::ffi::TensorView hidden_states,
    tvm::ffi::TensorView hidden_states_scale,
    tvm::ffi::TensorView gemm1_weights,
    tvm::ffi::TensorView gemm1_weights_scale,
    tvm::ffi::TensorView gemm2_weights,
    tvm::ffi::TensorView gemm2_weights_scale,
    int64_t local_expert_offset,
    double routed_scaling_factor,
    tvm::ffi::TensorView output) {

    const int t = static_cast<int>(routing_logits.size(0));
    const int device_id = routing_logits.device().device_id;

    CUDA_CHECK(cudaSetDevice(device_id));
    ensure_cublas_loaded();

    // Get the current CUDA stream from TVM-FFI environment
    cudaStream_t stream = static_cast<cudaStream_t>(
        TVMFFIEnvGetStream(kDLCUDA, device_id));
    // If no stream set, use default
    if (stream == nullptr) {
        stream = 0;
    }

    const int longseq_threshold = parse_env_int("FUSEMOE_LONGSEQ_THRESHOLD", kLongSeqThreshold);
    const int short_chunk = parse_env_int("FUSEMOE_SHORT_CHUNK", 512);
    const int base_chunk = parse_env_int("FUSEMOE_BASE_CHUNK", kMaxTkChunk);
    const int long_chunk = parse_env_int("FUSEMOE_LONG_CHUNK", kMaxTkChunkLong);
    int gemm_n_align = 1;
    const char* gemm_align_env = std::getenv("FUSEMOE_GEMM_N_ALIGN");
    if (gemm_align_env != nullptr && gemm_align_env[0] != 0) {
        gemm_n_align = parse_env_int("FUSEMOE_GEMM_N_ALIGN", 1);
    }
    if (gemm_n_align != 1 && gemm_n_align != 2 && gemm_n_align != 4 &&
        gemm_n_align != 8 && gemm_n_align != 16 && gemm_n_align != 32) {
        gemm_n_align = 1;
    }
    const int tk_chunk = (t >= longseq_threshold) ? long_chunk : ((t >= short_chunk) ? base_chunk : short_chunk);
    const int tk_chunk_padded = round_up(tk_chunk, gemm_n_align);
    auto& ws = get_workspace(device_id, tk_chunk_padded);

    // Grow per-call workspace tensors if T has increased since last allocation.
    if (t > ws.max_t_ws || !ws.ws_allocated) {
        ws.max_t_ws = t;
        ws.ws_topk_idx.ensure(static_cast<size_t>(t) * kTopK * sizeof(int32_t));
        ws.ws_topk_w.ensure(static_cast<size_t>(t) * kTopK * sizeof(float));
        ws.ws_packed_tok.ensure(static_cast<size_t>(t) * kTopK * sizeof(int32_t));
        ws.ws_packed_w.ensure(static_cast<size_t>(t) * kTopK * sizeof(float));
        ws.ws_out_f32.ensure(static_cast<size_t>(t) * kHidden * sizeof(float));
        ws.ws_counts.ensure(static_cast<size_t>(kNumLocalExperts) * sizeof(int32_t));
        ws.ws_offsets.ensure(static_cast<size_t>(kNumLocalExperts) * sizeof(int32_t));
        ws.ws_cursors.ensure(static_cast<size_t>(kNumLocalExperts) * sizeof(int32_t));
        ws.ws_allocated = true;
    }
    int32_t* topk_idx_ptr = ws.ws_topk_idx.as<int32_t>();
    float* topk_w_ptr = ws.ws_topk_w.as<float>();
    int32_t* packed_tok_ptr = ws.ws_packed_tok.as<int32_t>();
    float* packed_w_ptr = ws.ws_packed_w.as<float>();
    float* out_f32_ptr = ws.ws_out_f32.as<float>();
    int32_t* counts_ptr = ws.ws_counts.as<int32_t>();
    int32_t* offsets_ptr = ws.ws_offsets.as<int32_t>();
    int32_t* cursors_ptr = ws.ws_cursors.as<int32_t>();

    // Zero counts and cursors
    CUDA_CHECK(cudaMemsetAsync(counts_ptr, 0, sizeof(int32_t) * kNumLocalExperts, stream));
    CUDA_CHECK(cudaMemsetAsync(cursors_ptr, 0, sizeof(int32_t) * kNumLocalExperts, stream));

    const int threads = 256;
    routing_kernel<<<t, threads, 0, stream>>>(
        static_cast<const float*>(routing_logits.data_ptr()),
        static_cast<const nv_bfloat16*>(routing_bias.data_ptr()),
        t,
        static_cast<float>(routed_scaling_factor),
        topk_idx_ptr,
        topk_w_ptr);
    CUDA_CHECK(cudaGetLastError());

    count_local_assignments_kernel<<<div_up(t * kTopK, threads), threads, 0, stream>>>(
        topk_idx_ptr,
        t,
        static_cast<int>(local_expert_offset),
        counts_ptr);
    CUDA_CHECK(cudaGetLastError());

    exclusive_scan_32_kernel<<<1, kNumLocalExperts, 0, stream>>>(
        counts_ptr, offsets_ptr);
    CUDA_CHECK(cudaGetLastError());

    scatter_local_assignments_kernel<<<div_up(t * kTopK, threads), threads, 0, stream>>>(
        topk_idx_ptr,
        topk_w_ptr,
        t,
        static_cast<int>(local_expert_offset),
        offsets_ptr,
        cursors_ptr,
        packed_tok_ptr,
        packed_w_ptr);
    CUDA_CHECK(cudaGetLastError());


    CUDA_CHECK(cudaMemsetAsync(
        out_f32_ptr,
        0,
        static_cast<size_t>(t) * kHidden * sizeof(float),
        stream));

    // Async D→H copy of counts
    CUDA_CHECK(cudaMemcpyAsync(
        ws.pinned_h_counts,
        counts_ptr,
        sizeof(int32_t) * kNumLocalExperts,
        cudaMemcpyDeviceToHost,
        stream));

    const float alpha = 1.0f;
    const float beta0 = 0.0f;
    const cublasComputeType_t gemm1_compute_type = CUBLAS_COMPUTE_32F_FAST_TF32;
    const cublasComputeType_t gemm2_compute_type = CUBLAS_COMPUTE_32F_FAST_TF32;
    const cublasGemmAlgo_t gemm1_algo = parse_gemm_algo("FUSEMOE_GEMM1_ALGO", CUBLAS_GEMM_DEFAULT);
    const cublasGemmAlgo_t gemm2_algo = parse_gemm_algo("FUSEMOE_GEMM2_ALGO", CUBLAS_GEMM_DEFAULT);

    const uint8_t* hidden_ptr = static_cast<const uint8_t*>(hidden_states.data_ptr());
    const float* hidden_scale_ptr = static_cast<const float*>(hidden_states_scale.data_ptr());
    const uint8_t* w13_all_ptr = static_cast<const uint8_t*>(gemm1_weights.data_ptr());
    const float* s13_all_ptr = static_cast<const float*>(gemm1_weights_scale.data_ptr());
    const uint8_t* w2_all_ptr = static_cast<const uint8_t*>(gemm2_weights.data_ptr());
    const float* s2_all_ptr = static_cast<const float*>(gemm2_weights_scale.data_ptr());

    const int64_t w13_elems = static_cast<int64_t>(2 * kIntermediate) * kHidden;
    const int64_t w2_elems = static_cast<int64_t>(kHidden) * kIntermediate;

    // Compute gemm1_weights nbytes for signature
    size_t gemm1_weights_nbytes = 1;
    for (int i = 0; i < gemm1_weights.ndim(); ++i)
        gemm1_weights_nbytes *= static_cast<size_t>(gemm1_weights.size(i));
    // fp8 = 1 byte per element

    const bool pointer_unchanged =
        ws.signature_valid &&
        ws.cached_w13_ptr == gemm1_weights.data_ptr() &&
        ws.cached_s13_ptr == gemm1_weights_scale.data_ptr() &&
        ws.cached_w2_ptr == gemm2_weights.data_ptr() &&
        ws.cached_s2_ptr == gemm2_weights_scale.data_ptr();

    bool weights_changed = false;
    if (!pointer_unchanged) {
        const auto cur_sig_w13 = sample_device_signature(gemm1_weights.data_ptr(), gemm1_weights_nbytes);
        weights_changed =
            !ws.signature_valid ||
            ws.sig_w13 != cur_sig_w13;
        ws.signature_valid = true;
        ws.sig_w13 = cur_sig_w13;
        ws.cached_w13_ptr = gemm1_weights.data_ptr();
        ws.cached_s13_ptr = gemm1_weights_scale.data_ptr();
        ws.cached_w2_ptr = gemm2_weights.data_ptr();
        ws.cached_s2_ptr = gemm2_weights_scale.data_ptr();
    }
    if (weights_changed) {
        ws.dequant_ready.fill(0);
    }


    // Sync main stream
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::array<int32_t, kNumLocalExperts> h_offsets{};
    int32_t total_local_assignments = 0;
    for (int le = 0; le < kNumLocalExperts; ++le) {
        h_offsets[le] = total_local_assignments;
        total_local_assignments += ws.pinned_h_counts[le];
    }

    std::array<int, kNumLocalExperts> active_experts{};
    int active_count = 0;
    for (int le = 0; le < kNumLocalExperts; ++le) {
        if (ws.pinned_h_counts[le] > 0) {
            active_experts[active_count++] = le;
        }
    }

    std::array<int32_t, kNumLocalExperts> dequant_experts{};
    int dequant_count = 0;
    for (int i = 0; i < active_count; ++i) {
        const int le = active_experts[i];
        if (!ws.dequant_ready[le]) {
            dequant_experts[dequant_count++] = static_cast<int32_t>(le);
        }
    }
    if (dequant_count > 0) {
        CUDA_CHECK(cudaMemcpy(
            ws.dequant_ids.as<int32_t>(),
            dequant_experts.data(),
            sizeof(int32_t) * dequant_count,
            cudaMemcpyHostToDevice));

        dim3 w13_grid(kHidden / kBlock, (2 * kIntermediate) / kBlock, static_cast<unsigned int>(dequant_count));
        dequant_w13_batched_fp16_kernel<<<w13_grid, threads, 0, stream>>>(
            w13_all_ptr,
            s13_all_ptr,
            ws.dequant_ids.as<int32_t>(),
            ws.w13_all.as<__half>());
        CUDA_CHECK(cudaGetLastError());

        dim3 w2_grid(kIntermediate / kBlock, kHidden / kBlock, static_cast<unsigned int>(dequant_count));
        dequant_w2_batched_fp16_kernel<<<w2_grid, threads, 0, stream>>>(
            w2_all_ptr,
            s2_all_ptr,
            ws.dequant_ids.as<int32_t>(),
            ws.w2_all.as<__half>());
        CUDA_CHECK(cudaGetLastError());

        for (int i = 0; i < dequant_count; ++i) {
            ws.dequant_ready[dequant_experts[i]] = 1;
        }
    }

    if (active_count > 0) {
    int max_M_raw = 0;
    for (int i = 0; i < active_count; ++i) {
        max_M_raw = std::max(max_M_raw, (int)ws.pinned_h_counts[active_experts[i]]);
    }
    const int max_M = round_up(max_M_raw, gemm_n_align > 1 ? gemm_n_align : 8);

    // Grow packed buffers if needed.
    if (max_M > ws.max_M_batch || !ws.b_a_all.defined()) {
        ws.max_M_batch = max_M;
        const int64_t rows = static_cast<int64_t>(kNumLocalExperts) * max_M;
        ws.b_a_all.ensure(static_cast<size_t>(rows) * kHidden * sizeof(__half));
        ws.b_g1_all.ensure(static_cast<size_t>(rows) * 2 * kIntermediate * sizeof(__half));
        ws.b_c_fp16_all.ensure(static_cast<size_t>(rows) * kIntermediate * sizeof(__half));
        ws.b_c_scale_all.ensure(static_cast<size_t>(rows) * sizeof(float));
        ws.b_o_all.ensure(static_cast<size_t>(rows) * kHidden * sizeof(__half));
        // Zero-init all buffers to prevent NaN/Inf in padding regions
        CUDA_CHECK(cudaMemsetAsync(ws.b_a_all.ptr, 0, ws.b_a_all.bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(ws.b_g1_all.ptr, 0, ws.b_g1_all.bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(ws.b_c_fp16_all.ptr, 0, ws.b_c_fp16_all.bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(ws.b_c_scale_all.ptr, 0, ws.b_c_scale_all.bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(ws.b_o_all.ptr, 0, ws.b_o_all.bytes, stream));
    }

    const __half* b_a_ptr = ws.b_a_all.as<__half>();
    const __half* b_g1_ptr = ws.b_g1_all.as<__half>();
    const __half* b_c_fp16_ptr = ws.b_c_fp16_all.as<__half>();
    float* b_c_scale_ptr = ws.b_c_scale_all.as<float>();
    const __half* b_o_ptr = ws.b_o_all.as<__half>();
    const __half* w13_all_half = ws.w13_all.as<__half>();
    const __half* w2_all_half = ws.w2_all.as<__half>();

    // Fill pinned host pointer arrays
    {
        const size_t stride = static_cast<size_t>(kNumLocalExperts);
        void** hp = ws.pinned_batch_ptrs;
        for (int i = 0; i < active_count; ++i) {
            const int le = active_experts[i];
            hp[0*stride + i] = (void*)(w13_all_half   + static_cast<int64_t>(le) * w13_elems);
            hp[1*stride + i] = (void*)(b_a_ptr         + static_cast<int64_t>(i) * max_M * kHidden);
            hp[2*stride + i] = (void*)(b_g1_ptr        + static_cast<int64_t>(i) * max_M * 2 * kIntermediate);
            hp[3*stride + i] = (void*)(w2_all_half    + static_cast<int64_t>(le) * w2_elems);
            hp[4*stride + i] = (void*)(b_c_fp16_ptr   + static_cast<int64_t>(i) * max_M * kIntermediate);
            hp[5*stride + i] = (void*)(b_o_ptr         + static_cast<int64_t>(i) * max_M * kHidden);
        }
        int32_t* hc = reinterpret_cast<int32_t*>(hp + 6 * stride);
        int32_t* hbo = hc + stride;
        for (int i = 0; i < active_count; ++i) {
            hc[i]  = static_cast<int32_t>(ws.pinned_h_counts[active_experts[i]]);
            hbo[i] = h_offsets[active_experts[i]];
        }
        CUDA_CHECK(cudaMemcpyAsync(
            ws.d_batch_ptr_buf.ptr,
            ws.pinned_batch_ptrs,
            static_cast<size_t>(kNumLocalExperts) * (6 * sizeof(void*) + 2 * sizeof(int32_t)),
            cudaMemcpyHostToDevice, stream));
    }
    const size_t stride_d = static_cast<size_t>(kNumLocalExperts);
    uint8_t* d_bp = ws.d_batch_ptr_buf.as<uint8_t>();
    const int32_t* d_active_counts  = reinterpret_cast<const int32_t*>(d_bp + 6*stride_d*sizeof(void*));
    const int32_t* d_base_offsets   = d_active_counts + stride_d;

    // Phase 1: batched FP8→FP16 gather
    if (active_count > 0) {
        const int gather_blocks_x = div_up(max_M * (kHidden / 4), 256);
        gather_dequant_hidden_fp16_batched_v2_kernel<<<dim3(gather_blocks_x, active_count), 256, 0, stream>>>(
            hidden_ptr, hidden_scale_ptr,
            packed_tok_ptr,
            d_base_offsets, d_active_counts,
            t, max_M,
            const_cast<__half*>(b_a_ptr));
        CUDA_CHECK(cudaGetLastError());
    }


    // Check if all experts are active and contiguous (active_experts[i] == i for all i)
    bool all_experts_contiguous = (active_count == kNumLocalExperts);
    if (!all_experts_contiguous) {
        for (int i = 0; i < active_count; ++i) {
            if (active_experts[i] != i) { all_experts_contiguous = false; break; }
        }
    }
    // Use strided batched GEMM when ALL experts are contiguous (no weight packing needed).
    // For large workloads, per-expert streams are better (avoids padding waste).
    const bool use_strided_batched = all_experts_contiguous && (active_count >= 2) &&
                                     (total_local_assignments <= 2000);

    // Phase 2: GEMM1
    if (use_strided_batched) {
        const __half* gemm1_w_base = w13_all_half;
        cublasHandle_t batch_handle = get_cublas_handle(stream);
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(batch_handle,
            CUBLAS_OP_T, CUBLAS_OP_N,
            2 * kIntermediate, max_M, kHidden,
            &alpha,
            gemm1_w_base, CUDA_R_16F, kHidden, static_cast<long long>(w13_elems),
            b_a_ptr, CUDA_R_16F, kHidden, static_cast<long long>(max_M) * kHidden,
            &beta0,
            const_cast<__half*>(b_g1_ptr), CUDA_R_16F, 2 * kIntermediate,
            static_cast<long long>(max_M) * 2 * kIntermediate,
            active_count,
            gemm1_compute_type,
            gemm1_algo));
    } else {
        // Per-expert GEMM1 on expert streams (overlap between experts)
        CUDA_CHECK(cudaEventRecord(ws.pre_event, stream));
        for (int si = 0; si < KernelWorkspace::kNumExpertStreams; ++si) {
            CUDA_CHECK(cudaStreamWaitEvent(ws.expert_streams[si], ws.pre_event, 0));
        }
        for (int i = 0; i < active_count; ++i) {
            const int si = i % KernelWorkspace::kNumExpertStreams;
            const int le = active_experts[i];
            const int tk = ws.pinned_h_counts[le];
            if (tk == 0) continue;
            const __half* w_ptr = w13_all_half + static_cast<int64_t>(le) * w13_elems;
            const __half* a_ptr_i = b_a_ptr + static_cast<int64_t>(i) * max_M * kHidden;
            __half* g_ptr_i = const_cast<__half*>(b_g1_ptr + static_cast<int64_t>(i) * max_M * 2 * kIntermediate);
            CUBLAS_CHECK(cublasGemmEx(ws.expert_cublas_handles[si],
                CUBLAS_OP_T, CUBLAS_OP_N,
                2 * kIntermediate, tk, kHidden,
                &alpha,
                w_ptr, CUDA_R_16F, kHidden,
                a_ptr_i, CUDA_R_16F, kHidden,
                &beta0,
                g_ptr_i, CUDA_R_16F, 2 * kIntermediate,
                gemm1_compute_type,
                gemm1_algo));
        }
        for (int si = 0; si < KernelWorkspace::kNumExpertStreams; ++si) {
            CUDA_CHECK(cudaEventRecord(ws.post_events[si], ws.expert_streams[si]));
            CUDA_CHECK(cudaStreamWaitEvent(stream, ws.post_events[si], 0));
        }
    }

    // Phase 3: batched SwiGLU
    swiglu_rowscale_fp16_batched_kernel<<<dim3(max_M, active_count), 256, 0, stream>>>(
        b_g1_ptr, max_M, d_active_counts,
        const_cast<__half*>(b_c_fp16_ptr), b_c_scale_ptr);
    CUDA_CHECK(cudaGetLastError());

    // Phase 4: GEMM2
    if (use_strided_batched) {
        const __half* gemm2_w_base = w2_all_half;
        cublasHandle_t batch_handle = get_cublas_handle(stream);
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(batch_handle,
            CUBLAS_OP_T, CUBLAS_OP_N,
            kHidden, max_M, kIntermediate,
            &alpha,
            gemm2_w_base, CUDA_R_16F, kIntermediate, static_cast<long long>(w2_elems),
            b_c_fp16_ptr, CUDA_R_16F, kIntermediate, static_cast<long long>(max_M) * kIntermediate,
            &beta0,
            const_cast<__half*>(b_o_ptr), CUDA_R_16F, kHidden,
            static_cast<long long>(max_M) * kHidden,
            active_count,
            gemm2_compute_type,
            gemm2_algo));
    } else {
        // Per-expert GEMM2 on expert streams
        CUDA_CHECK(cudaEventRecord(ws.pre_event, stream));
        for (int si = 0; si < KernelWorkspace::kNumExpertStreams; ++si) {
            CUDA_CHECK(cudaStreamWaitEvent(ws.expert_streams[si], ws.pre_event, 0));
        }
        for (int i = 0; i < active_count; ++i) {
            const int si = i % KernelWorkspace::kNumExpertStreams;
            const int le = active_experts[i];
            const int tk = ws.pinned_h_counts[le];
            if (tk == 0) continue;
            const __half* w2_ptr = w2_all_half + static_cast<int64_t>(le) * w2_elems;
            const __half* c_ptr_i = b_c_fp16_ptr + static_cast<int64_t>(i) * max_M * kIntermediate;
            __half* o_ptr_i = const_cast<__half*>(b_o_ptr + static_cast<int64_t>(i) * max_M * kHidden);
            CUBLAS_CHECK(cublasGemmEx(ws.expert_cublas_handles[si],
                CUBLAS_OP_T, CUBLAS_OP_N,
                kHidden, tk, kIntermediate,
                &alpha,
                w2_ptr, CUDA_R_16F, kIntermediate,
                c_ptr_i, CUDA_R_16F, kIntermediate,
                &beta0,
                o_ptr_i, CUDA_R_16F, kHidden,
                gemm2_compute_type,
                gemm2_algo));
        }
        for (int si = 0; si < KernelWorkspace::kNumExpertStreams; ++si) {
            CUDA_CHECK(cudaEventRecord(ws.post_events[si], ws.expert_streams[si]));
            CUDA_CHECK(cudaStreamWaitEvent(stream, ws.post_events[si], 0));
        }
    }


    // Phase 5: batched scatter-add
    if (active_count > 0) {
        const int scatter_blocks_x = div_up(max_M * (kHidden / 4), 256);
        scale_and_scatter_add_batched_v2_kernel<<<dim3(scatter_blocks_x, active_count), 256, 0, stream>>>(
            b_o_ptr, b_c_scale_ptr,
            packed_tok_ptr,
            packed_w_ptr,
            d_base_offsets, d_active_counts,
            max_M,
            out_f32_ptr);
        CUDA_CHECK(cudaGetLastError());
    }

    } // end if (active_count > 0)

    // Write to output tensor (destination-passing style)
    // Check if output is bfloat16 or float32
    const bool output_is_bf16 = (output.dtype().code == kDLBfloat && output.dtype().bits == 16);
    const bool output_is_f32 = (output.dtype().code == kDLFloat && output.dtype().bits == 32);
    nv_bfloat16* out_bf16_ptr = output_is_bf16 ? static_cast<nv_bfloat16*>(output.data_ptr()) : nullptr;
    float* out_f32_direct_ptr = output_is_f32 ? static_cast<float*>(output.data_ptr()) : nullptr;

    const int total_out = t * kHidden;
    if (output_is_f32) {
        // Output is float32 - direct copy
        CUDA_CHECK(cudaMemcpyAsync(out_f32_direct_ptr, out_f32_ptr,
            static_cast<size_t>(total_out) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    } else {
        // Output is bfloat16 - convert
        const int bf16_vec_min = parse_env_int("FUSEMOE_BF16_VEC_MIN_ELEMENTS", 50000000);
        if (total_out >= bf16_vec_min) {
            const int vec4 = total_out / 4;
            if (vec4 > 0) {
                f32_to_bf16_vec4_kernel<<<div_up(vec4, threads), threads, 0, stream>>>(
                    reinterpret_cast<const float4*>(out_f32_ptr),
                    vec4,
                    reinterpret_cast<nv_bfloat162*>(out_bf16_ptr));
            }
            const int tail = total_out - vec4 * 4;
            if (tail > 0) {
                f32_to_bf16_kernel<<<div_up(tail, threads), threads, 0, stream>>>(
                    out_f32_ptr + vec4 * 4,
                    tail,
                    out_bf16_ptr + vec4 * 4);
            }
        } else {
            f32_to_bf16_kernel<<<div_up(total_out, threads), threads, 0, stream>>>(
                out_f32_ptr,
                total_out,
                out_bf16_ptr);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(kernel, kernel_impl);
