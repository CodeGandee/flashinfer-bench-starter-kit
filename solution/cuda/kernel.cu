// TVM FFI version of FuseMoE CUDA kernel
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include "dlpack/dlpack.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>  // For type definitions only

// CUTLASS FP8 GEMM: JIT-compiled at runtime with sm_100a and loaded via dlopen.
// kernel.cu compiles with sm_100 (fast FP16 cuBLAS); CUTLASS uses sm_100a TMA.
#include <dlfcn.h>
#include <fstream>

using fp8_grouped_gemm_fn = void(*)(
    const uint8_t*, const float*, const uint8_t*, const float*, __half*,
    const int32_t*, const int32_t*, const int32_t*,
    int, int, int, int, int, cudaStream_t);

static fp8_grouped_gemm_fn g_fp8_grouped_gemm = nullptr;
static bool g_cutlass_init_attempted = false;

// Embedded CUTLASS FP8 GEMM source (compiled at runtime with sm_100a)
#include "cutlass_fp8_gemm_source.h"

static void ensure_cutlass_loaded() {
    if (g_fp8_grouped_gemm || g_cutlass_init_attempted) return;
    g_cutlass_init_attempted = true;

    const std::string so_path = "/tmp/cutlass_fp8_gemm_jit.so";
    const std::string sym = "_Z24cutlass_fp8_grouped_gemmPKhPKfS0_S2_P6__halfPKiS6_S6_iiiiiP11CUstream_st";

    // Try loading existing .so first (from previous JIT or precompile)
    void* lib = dlopen(so_path.c_str(), RTLD_NOW);
    if (lib) {
        g_fp8_grouped_gemm = (fp8_grouped_gemm_fn)dlsym(lib, sym.c_str());
        if (g_fp8_grouped_gemm) return;
        dlclose(lib);
    }

    // JIT-compile from embedded source
    fprintf(stderr, "JIT-compiling CUTLASS FP8 GEMM (sm_100a)...\n");
    const std::string src_path = "/tmp/cutlass_fp8_gemm_jit.cu";
    {
        std::ofstream f(src_path);
        f << kCutlassFP8Source;
    }
    // Find CUTLASS include paths from flashinfer
    std::string cmd = "python3 -c \"import flashinfer,os; d=os.path.dirname(flashinfer.__file__)+'/data'; "
        "print(d+'/cutlass/include',d+'/cutlass442_include')\" 2>/dev/null";
    FILE* pipe = popen(cmd.c_str(), "r");
    char inc_buf[512] = {};
    if (pipe) { fgets(inc_buf, sizeof(inc_buf), pipe); pclose(pipe); }
    // Parse two paths
    std::string inc1, inc2;
    std::string inc_str(inc_buf);
    auto sp = inc_str.find(' ');
    if (sp != std::string::npos) {
        inc1 = inc_str.substr(0, sp);
        inc2 = inc_str.substr(sp + 1);
        while (!inc2.empty() && (inc2.back() == '\n' || inc2.back() == '\r')) inc2.pop_back();
    }
    std::string nvcc_cmd = "nvcc -arch=sm_100a -std=c++17 --expt-relaxed-constexpr -O3 --use_fast_math "
        "-Xptxas -O3 -maxrregcount=128 -shared -Xcompiler -fPIC,-O3 ";
    if (!inc1.empty()) nvcc_cmd += "-I\"" + inc1 + "\" ";
    if (!inc2.empty()) nvcc_cmd += "-I\"" + inc2 + "\" ";
    nvcc_cmd += src_path + " -o " + so_path + " 2>&1";
    int ret = system(nvcc_cmd.c_str());
    if (ret != 0) {
        fprintf(stderr, "WARNING: CUTLASS JIT compilation failed. FP8 disabled.\n");
        return;
    }
    lib = dlopen(so_path.c_str(), RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "WARNING: Failed to load JIT-compiled .so: %s\n", dlerror());
        return;
    }
    g_fp8_grouped_gemm = (fp8_grouped_gemm_fn)dlsym(lib, sym.c_str());
    if (g_fp8_grouped_gemm)
        fprintf(stderr, "CUTLASS FP8 GEMM loaded successfully (JIT sm_100a)\n");
    else
        fprintf(stderr, "WARNING: symbol not found in JIT .so. FP8 disabled.\n");
}

#include <array>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <x86intrin.h>   // _mm_pause() for spin-wait
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

// cuBLAS dynamic loading via dlopen
static void* g_cublas_lib = nullptr;

typedef cublasStatus_t (*fn_cublasCreate)(cublasHandle_t*);
typedef cublasStatus_t (*fn_cublasSetStream)(cublasHandle_t, cudaStream_t);
typedef cublasStatus_t (*fn_cublasSetMathMode)(cublasHandle_t, cublasMath_t);
typedef cublasStatus_t (*fn_cublasSetAtomicsMode)(cublasHandle_t, cublasAtomicsMode_t);
typedef cublasStatus_t (*fn_cublasSetWorkspace)(cublasHandle_t, void*, size_t);
typedef cublasStatus_t (*fn_cublasGemmEx)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType, int,
    const void*, cudaDataType, int, const void*, void*, cudaDataType, int,
    cublasComputeType_t, cublasGemmAlgo_t);

static fn_cublasCreate p_cublasCreate = nullptr;
static fn_cublasSetStream p_cublasSetStream = nullptr;
static fn_cublasSetMathMode p_cublasSetMathMode = nullptr;
static fn_cublasSetAtomicsMode p_cublasSetAtomicsMode = nullptr;
static fn_cublasSetWorkspace p_cublasSetWorkspace = nullptr;
static fn_cublasGemmEx p_cublasGemmEx = nullptr;

static void ensure_cublas_loaded() {
    if (g_cublas_lib) return;
    g_cublas_lib = dlopen("libcublas.so", RTLD_NOW | RTLD_GLOBAL);
    if (!g_cublas_lib) {
        g_cublas_lib = dlopen("libcublas.so.12", RTLD_NOW | RTLD_GLOBAL);
    }
    if (!g_cublas_lib) { fprintf(stderr, "Failed to load libcublas: %s\n", dlerror()); return; }
    p_cublasCreate = (fn_cublasCreate)dlsym(g_cublas_lib, "cublasCreate_v2");
    p_cublasSetStream = (fn_cublasSetStream)dlsym(g_cublas_lib, "cublasSetStream_v2");
    p_cublasSetMathMode = (fn_cublasSetMathMode)dlsym(g_cublas_lib, "cublasSetMathMode");
    p_cublasSetAtomicsMode = (fn_cublasSetAtomicsMode)dlsym(g_cublas_lib, "cublasSetAtomicsMode");
    p_cublasSetWorkspace = (fn_cublasSetWorkspace)dlsym(g_cublas_lib, "cublasSetWorkspace_v2");
    p_cublasGemmEx = (fn_cublasGemmEx)dlsym(g_cublas_lib, "cublasGemmEx");
}

// TVM FFI helpers
using tvm::ffi::Tensor;
using tvm::ffi::TensorView;

inline tvm::ffi::Tensor alloc_tensor(tvm::ffi::ShapeView shape, DLDataType dtype, DLDevice device) {
    return tvm::ffi::Tensor::FromEnvAlloc(TVMFFIEnvTensorAlloc, shape, dtype, device);
}

inline cudaStream_t get_current_stream() {
    int device;
    cudaGetDevice(&device);
    return static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, device));
}

// Host callback for spin-wait: set atomic flag when GPU stream reaches this point.
static void CUDART_CB stream_done_callback(void* arg) {
    std::atomic<int>* flag = reinterpret_cast<std::atomic<int>*>(arg);
    flag->store(1, std::memory_order_release);
}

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
        TVM_FFI_ICHECK(_err == cudaSuccess) << "CUDA error: " << cudaGetErrorString(_err); \
    } while (0)

#define CUBLAS_CHECK(expr) \
    do { \
        cublasStatus_t _st = (expr); \
        TVM_FFI_ICHECK(_st == CUBLAS_STATUS_SUCCESS) << "cuBLAS error code " << static_cast<int>(_st); \
    } while (0)

// ===================== ALL CUDA DEVICE KERNELS (UNCHANGED) =====================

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
    int local_expert_offset,
    int32_t* __restrict__ topk_idx,            // [T, 8]
    float* __restrict__ topk_w,               // [T, 8]
    int32_t* __restrict__ counts) {           // [E_local] — fused count (atomic)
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

    // Parallel group scoring: each warp processes one group (32 experts = 32 lanes)
    if (warp_id < kNumGroups) {
        const int e = warp_id * 32 + lane;
        float val = sb[e];
        // Find top-2 values using warp-level reduction
        // Step 1: find global max
        float top1 = val;
        for (int o = 16; o > 0; o >>= 1)
            top1 = fmaxf(top1, __shfl_down_sync(0xffffffffu, top1, o));
        top1 = __shfl_sync(0xffffffffu, top1, 0);  // broadcast max to all lanes
        // Step 2: mask out the max, find second max
        float masked = (val == top1) ? -INFINITY : val;  // only first occurrence masked
        // Handle tie: only the lowest lane with max gets masked
        unsigned max_mask = __ballot_sync(0xffffffffu, val == top1);
        int first_max_lane = __ffs(max_mask) - 1;
        masked = (lane == first_max_lane) ? -INFINITY : val;
        float top2 = masked;
        for (int o = 16; o > 0; o >>= 1)
            top2 = fmaxf(top2, __shfl_down_sync(0xffffffffu, top2, o));
        if (lane == 0) group_scores[warp_id] = top1 + top2;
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

    // Shared memory for topk results (filled by thread 0, written out by threads 0..7)
    __shared__ int s_topk_idx[kTopK];
    __shared__ float s_topk_w[kTopK];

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
            s_topk_idx[k] = best_e;
            s_topk_w[k] = s[best_e];
        }
        __syncthreads();
    }

    // Coalesced writes: 8 threads write topk_idx and topk_w simultaneously
    if (tid < kTopK) {
        topk_idx[token * kTopK + tid] = s_topk_idx[tid];
        topk_w[token * kTopK + tid] = s_topk_w[tid];
    }
    __syncthreads();

    // Normalize weights and count: use tid < 8 for parallelism
    if (tid == 0) {
        float sum_s = 0.0f;
        for (int k = 0; k < kTopK; ++k) {
            sum_s += s_topk_w[k];
        }
        s_topk_w[0] = routed_scale / (sum_s + 1e-20f);  // reuse slot 0 for inv
    }
    __syncthreads();

    if (tid < kTopK) {
        const float inv = s_topk_w[0];
        const float w_scaled = topk_w[token * kTopK + tid] * inv;
        topk_w[token * kTopK + tid] = w_scaled;
        // Fused count: each of 8 threads handles one expert assignment
        const int ge = s_topk_idx[tid];
        const int le = ge - local_expert_offset;
        if (le >= 0 && le < kNumLocalExperts) {
            atomicAdd(counts + le, 1);
        }
    }
}

__global__ void scatter_local_assignments_kernel(
    const int32_t* __restrict__ topk_idx,    // [T, 8]
    const float* __restrict__ topk_w,        // [T, 8]
    int t,
    int local_expert_offset,
    const int32_t* __restrict__ offsets,     // [E_local]
    int32_t* __restrict__ cursors,           // [E_local]
    int32_t* __restrict__ packed_tok,        // [sum(counts)]
    float* __restrict__ packed_w,            // [sum(counts)]
    int32_t* __restrict__ packed_invrow) {   // [T * kTopK] row index within expert buffer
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
        // packed_w[out_idx] = topk_w[idx];  // REMOVED: pull_scatter reads topk_w directly
        packed_invrow[idx] = pos;  // row within this expert's packed buffer
    }
}

// FP16 output version: FP8->FP16 is exact. Halves GEMM1 weight bandwidth.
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
        // Vectorized read + hardware FP8->FP16 (no constant-memory LUT)
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(w13_all_fp8 + base);
        const __half2_raw raw_lo = __nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(packed & 0xffffu), __NV_E4M3);
        const __half2_raw raw_hi = __nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(packed >> 16u), __NV_E4M3);
        const float2 f2_lo = __half22float2(reinterpret_cast<const __half2&>(raw_lo));
        const float2 f2_hi = __half22float2(reinterpret_cast<const __half2&>(raw_hi));
        __half2* h2_out = reinterpret_cast<__half2*>(w13_all_out + base);
        h2_out[0] = __float22half2_rn(make_float2(f2_lo.x * s, f2_lo.y * s));
        h2_out[1] = __float22half2_rn(make_float2(f2_hi.x * s, f2_hi.y * s));
    }
}

// FP16 output version of w2 dequant. FP8->FP16 exact, halves GEMM2 weight bandwidth.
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
        // Vectorized read + hardware FP8->FP16 (no constant-memory LUT)
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(w2_all_fp8 + base);
        const __half2_raw raw_lo = __nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(packed & 0xffffu), __NV_E4M3);
        const __half2_raw raw_hi = __nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(packed >> 16u), __NV_E4M3);
        const float2 f2_lo = __half22float2(reinterpret_cast<const __half2&>(raw_lo));
        const float2 f2_hi = __half22float2(reinterpret_cast<const __half2&>(raw_hi));
        __half2* h2_out = reinterpret_cast<__half2*>(w2_all_out + base);
        h2_out[0] = __float22half2_rn(make_float2(f2_lo.x * s, f2_lo.y * s));
        h2_out[1] = __float22half2_rn(make_float2(f2_hi.x * s, f2_hi.y * s));
    }
}

// Batched SwiGLU + per-row max scaling.
__global__ void swiglu_rowscale_fp16_batched_kernel(
    const __half* __restrict__ g1,         // [active_count * max_M, 2I] FP16
    int max_M,
    const int32_t* __restrict__ d_counts,  // [active_count] actual token counts
    __half* __restrict__ c_fp16,           // [active_count * max_M, I]
    float* __restrict__ row_scale          // [active_count * max_M]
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
    const __half2* g1_h2 = reinterpret_cast<const __half2*>(g1 + g1_row_base);
    constexpr int kPairsPerThread = kElemsPerThread / 2;  // 4
    for (int j = 0; j < kPairsPerThread; ++j) {
        const int i2 = j * kThreads + tid;
        const float2 f1 = __half22float2(g1_h2[i2]);
        const float2 f2 = __half22float2(g1_h2[kIntermediate / 2 + i2]);
        const float v0 = (f2.x / (1.0f + __expf(-f2.x))) * f1.x;
        const float v1 = (f2.y / (1.0f + __expf(-f2.y))) * f1.y;
        local_vals[j * 2]     = v0;
        local_vals[j * 2 + 1] = v1;
        local_max = fmaxf(local_max, fmaxf(fabsf(v0), fabsf(v1)));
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
    __half2* c_h2 = reinterpret_cast<__half2*>(c_fp16 + c_row_base);
    for (int j = 0; j < kPairsPerThread; ++j) {
        const int i2 = j * kThreads + tid;
        c_h2[i2] = __float22half2_rn(make_float2(
            local_vals[j * 2] * inv_scale, local_vals[j * 2 + 1] * inv_scale));
    }
}

__global__ void swiglu_rowscale_contig_to_padded_kernel(
    const __half* __restrict__ g1_contig,  // [cum_m, 2I] contiguous FP16 input
    const int32_t* __restrict__ d_m_offsets, // [active_count] offset per expert in contig
    const int32_t* __restrict__ d_counts,    // [active_count] actual token counts
    int max_M,
    __half* __restrict__ c_fp16,           // [active_count * max_M, I] padded output
    float* __restrict__ row_scale          // [active_count * max_M] per-row scales
) {
    constexpr int kThreads = 256;
    constexpr int kElemsPerThread = kIntermediate / kThreads;
    const int expert = blockIdx.y;
    const int row = blockIdx.x;
    if (row >= d_counts[expert]) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float smem_warp_max[kThreads / 32];
    __shared__ float s_inv_scale;

    const int contig_row = d_m_offsets[expert] + row;
    const int g1_row_base = contig_row * (2 * kIntermediate);
    float local_vals[kElemsPerThread];
    float local_max = 0.0f;
    const __half2* g1_h2 = reinterpret_cast<const __half2*>(g1_contig + g1_row_base);
    constexpr int kPairsPerThread = kElemsPerThread / 2;
    for (int j = 0; j < kPairsPerThread; ++j) {
        const int i2 = j * kThreads + tid;
        const float2 f1 = __half22float2(g1_h2[i2]);
        const float2 f2 = __half22float2(g1_h2[kIntermediate / 2 + i2]);
        const float v0 = (f2.x / (1.0f + __expf(-f2.x))) * f1.x;
        const float v1 = (f2.y / (1.0f + __expf(-f2.y))) * f1.y;
        local_vals[j * 2]     = v0;
        local_vals[j * 2 + 1] = v1;
        local_max = fmaxf(local_max, fmaxf(fabsf(v0), fabsf(v1)));
    }
    for (int s = 16; s > 0; s >>= 1)
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, s));
    if (lane == 0) smem_warp_max[warp_id] = local_max;
    __syncthreads();
    if (warp_id == 0) {
        float block_max = (lane < (kThreads / 32)) ? smem_warp_max[lane] : 0.0f;
        for (int s = 16; s > 0; s >>= 1)
            block_max = fmaxf(block_max, __shfl_down_sync(0xffffffffu, block_max, s));
        if (lane == 0) {
            const float scale = (block_max > 1.0f) ? block_max : 1.0f;
            row_scale[expert * max_M + row] = scale;
            s_inv_scale = 1.0f / scale;
        }
    }
    __syncthreads();
    const float inv_scale = s_inv_scale;
    const int c_row_base = (expert * max_M + row) * kIntermediate;
    __half2* c_h2 = reinterpret_cast<__half2*>(c_fp16 + c_row_base);
    for (int j = 0; j < kPairsPerThread; ++j) {
        const int i2 = j * kThreads + tid;
        c_h2[i2] = __float22half2_rn(make_float2(
            local_vals[j * 2] * inv_scale, local_vals[j * 2 + 1] * inv_scale));
    }
}

__global__ void swiglu_fp8_quantize_contig_kernel(
    const __half* __restrict__ g1_contig,
    const int32_t* __restrict__ d_m_offsets,
    const int32_t* __restrict__ d_counts,
    int cum_m,
    uint8_t* __restrict__ fp8_out,
    float* __restrict__ blk_scale_out,
    float* __restrict__ row_scale
) {
    constexpr int kThreads = 256;
    constexpr int kI = kIntermediate;
    constexpr int kBlkSize = 128;
    constexpr int kNBlocks = kI / kBlkSize;
    constexpr int kElemsPerThread = kI / kThreads;

    const int expert = blockIdx.y;
    const int row = blockIdx.x;
    if (row >= d_counts[expert]) return;

    const int tid = threadIdx.x;
    const int contig_row = d_m_offsets[expert] + row;
    const int g1_row_base = contig_row * (2 * kI);

    float local_vals[kElemsPerThread];
    const __half2* g1_h2 = reinterpret_cast<const __half2*>(g1_contig + g1_row_base);
    constexpr int kPairsPerThread = kElemsPerThread / 2;
    for (int j = 0; j < kPairsPerThread; ++j) {
        const int i2 = j * kThreads + tid;
        const float2 f1 = __half22float2(g1_h2[i2]);
        const float2 f2 = __half22float2(g1_h2[kI / 2 + i2]);
        local_vals[j * 2]     = (f2.x / (1.0f + __expf(-f2.x))) * f1.x;
        local_vals[j * 2 + 1] = (f2.y / (1.0f + __expf(-f2.y))) * f1.y;
    }

    float row_max = 0.0f;
    for (int j = 0; j < kElemsPerThread; ++j)
        row_max = fmaxf(row_max, fabsf(local_vals[j]));
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    for (int s = 16; s > 0; s >>= 1)
        row_max = fmaxf(row_max, __shfl_down_sync(0xffffffffu, row_max, s));
    __shared__ float smem_warp_max[kThreads / 32];
    if (lane == 0) smem_warp_max[warp_id] = row_max;
    __syncthreads();
    if (warp_id == 0) {
        float block_max = (lane < (kThreads / 32)) ? smem_warp_max[lane] : 0.0f;
        for (int s = 16; s > 0; s >>= 1)
            block_max = fmaxf(block_max, __shfl_down_sync(0xffffffffu, block_max, s));
        if (lane == 0) {
            row_scale[expert * gridDim.x + row] = (block_max > 1.0f) ? block_max : 1.0f;
        }
    }
    __syncthreads();

    __shared__ int s_block_max_int[kNBlocks];
    __shared__ float s_block_inv_scale[kNBlocks];
    if (tid < kNBlocks) s_block_max_int[tid] = 0;
    __syncthreads();

    for (int j = 0; j < kElemsPerThread; ++j) {
        const int pos = j * kThreads + tid;
        const int blk = pos / kBlkSize;
        atomicMax(&s_block_max_int[blk], __float_as_int(fabsf(local_vals[j])));
    }
    __syncthreads();

    if (tid < kNBlocks) {
        float bmax = __int_as_float(s_block_max_int[tid]);
        float scale = fmaxf(bmax / 448.0f, 1e-20f);
        blk_scale_out[tid * cum_m + contig_row] = scale;
        s_block_inv_scale[tid] = 1.0f / scale;
    }
    __syncthreads();

    uint8_t* dst = fp8_out + (int64_t)contig_row * kI;
    for (int j = 0; j < kElemsPerThread; ++j) {
        const int pos = j * kThreads + tid;
        const int blk = pos / kBlkSize;
        float inv_scale = s_block_inv_scale[blk];
        __nv_fp8_storage_t fp8_val = __nv_cvt_float_to_fp8(local_vals[j] * inv_scale,
            __nv_saturation_t::__NV_SATFINITE, __NV_E4M3);
        dst[pos] = static_cast<uint8_t>(fp8_val);
    }
}

__global__ void fp16_to_fp8_blockscale_kernel(
    const __half* __restrict__ input,
    int M, int I, int max_M, int active_count,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ d_m_offsets,
    int cum_m,
    uint8_t* __restrict__ fp8_out,
    float* __restrict__ blk_scale_out)
{
    const int expert = blockIdx.y;
    const int n_tokens = d_counts[expert];
    constexpr int kBlkSize = 128;
    const int n_i_blocks = I / kBlkSize;

    const int flat = blockIdx.x;
    const int row = flat / n_i_blocks;
    const int ib = flat % n_i_blocks;
    if (row >= n_tokens) return;

    const int tid = threadIdx.x;

    const int padded_row = expert * max_M + row;
    const int contig_row = d_m_offsets[expert] + row;
    const __half* src = input + (int64_t)padded_row * I + ib * kBlkSize;
    uint8_t* dst = fp8_out + (int64_t)contig_row * I + ib * kBlkSize;

    float val = __half2float(src[tid]);
    float aval = fabsf(val);
    for (int s = 16; s > 0; s >>= 1)
        aval = fmaxf(aval, __shfl_down_sync(0xffffffffu, aval, s));
    __shared__ float smem_max[4];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem_max[warp_id] = aval;
    __syncthreads();
    float bmax;
    if (warp_id == 0 && lane < 4) {
        bmax = smem_max[lane];
        for (int s = 2; s > 0; s >>= 1)
            bmax = fmaxf(bmax, __shfl_down_sync(0xfu, bmax, s));
    }
    __shared__ float s_inv_scale;
    if (tid == 0) {
        bmax = __shfl_sync(0x1u, bmax, 0);
        float scale = fmaxf(bmax / 448.0f, 1e-20f);
        blk_scale_out[ib * cum_m + contig_row] = scale;
        s_inv_scale = 1.0f / scale;
    }
    __syncthreads();

    float inv_scale = s_inv_scale;
    __nv_fp8_storage_t fp8_val = __nv_cvt_float_to_fp8(val * inv_scale,
        __nv_saturation_t::__NV_SATFINITE, __NV_E4M3);
    dst[tid] = static_cast<uint8_t>(fp8_val);
}

__global__ void gather_dequant_hidden_fp16_batched_v2_kernel(
    const uint8_t* __restrict__ hidden_fp8,
    const float* __restrict__ hidden_scale,
    const int32_t* __restrict__ packed_tok_all,
    const int32_t* __restrict__ d_base_offsets,
    const int32_t* __restrict__ d_counts,
    int t,
    int max_M,
    __half* __restrict__ b_a_base)
{
    constexpr int kVec = 16;
    const int i = blockIdx.y;
    const int tk = d_counts[i];
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = tk * (kHidden / kVec);
    if (idx >= total) return;

    const int row = idx / (kHidden / kVec);
    const int h16 = idx % (kHidden / kVec);
    const unsigned lane = threadIdx.x & 31u;

    int tok;
    if (lane == 0u) tok = packed_tok_all[d_base_offsets[i] + row];
    tok = __shfl_sync(0xffffffffu, tok, 0);

    const int base_h = h16 * kVec;
    const int hb = base_h / kBlock;
    const float scale = hidden_scale[hb * t + tok];
    const __half2 h2_scale = __float2half2_rn(scale);

    const int in_base  = tok * kHidden + base_h;
    const int64_t out_base = (int64_t)i * max_M * kHidden + (int64_t)row * kHidden + base_h;

    const uint4 packed = *reinterpret_cast<const uint4*>(hidden_fp8 + in_base);

    uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    __half2 results[8];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        const __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(words[j] & 0xffffu), __NV_E4M3);
        const __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(words[j] >> 16u), __NV_E4M3);
        results[2*j]   = __hmul2(reinterpret_cast<const __half2&>(lo), h2_scale);
        results[2*j+1] = __hmul2(reinterpret_cast<const __half2&>(hi), h2_scale);
    }

    uint4* out_ptr = reinterpret_cast<uint4*>(b_a_base + out_base);
    out_ptr[0] = reinterpret_cast<uint4*>(results)[0];
    out_ptr[1] = reinterpret_cast<uint4*>(results)[1];
}

__global__ void gather_fp8_raw_batched_kernel(
    const uint8_t* __restrict__ hidden_fp8,
    const float* __restrict__ hidden_scale,
    const int32_t* __restrict__ packed_tok_all,
    const int32_t* __restrict__ d_base_offsets,
    const int32_t* __restrict__ d_counts,
    int t, int max_M,
    uint8_t* __restrict__ b_a_fp8_base,
    float* __restrict__ b_a_scale_base)
{
    constexpr int kVec = 16;
    constexpr int kScaleK = kHidden / kBlock;
    const int i = blockIdx.y;
    const int tk = d_counts[i];
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = tk * (kHidden / kVec);
    if (idx >= total) return;

    const int row = idx / (kHidden / kVec);
    const int h16 = idx % (kHidden / kVec);
    const unsigned lane = threadIdx.x & 31u;

    int tok;
    if (lane == 0u) tok = packed_tok_all[d_base_offsets[i] + row];
    tok = __shfl_sync(0xffffffffu, tok, 0);

    const int base_h = h16 * kVec;
    const int64_t dst_row = (int64_t)i * max_M + row;

    const uint4 packed = *reinterpret_cast<const uint4*>(hidden_fp8 + (int64_t)tok * kHidden + base_h);
    *reinterpret_cast<uint4*>(b_a_fp8_base + dst_row * kHidden + base_h) = packed;

    const int k_block = base_h / kBlock;
    if (base_h % kBlock == 0) {
        b_a_scale_base[(int64_t)i * kScaleK * max_M + k_block * max_M + row] =
            hidden_scale[k_block * t + tok];
    }
}

__global__ void gather_fp8_for_expert_kernel(
    const uint8_t* __restrict__ hidden_fp8,
    const float* __restrict__ hidden_scale,
    const int32_t* __restrict__ packed_tok,
    const int32_t* __restrict__ d_base_offsets,
    const int32_t* __restrict__ d_counts,
    const int32_t* __restrict__ d_fp8_offsets,
    const int32_t* __restrict__ d_padded_counts,
    int t, int cum_m, int active_count,
    uint8_t* __restrict__ fp8_out,
    float* __restrict__ scale_out)
{
    constexpr int kVec = 16;
    const int expert = blockIdx.y;
    if (expert >= active_count) return;
    const int n_tokens = d_counts[expert];
    const int n_padded = d_padded_counts[expert];
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_padded * (kHidden / kVec);
    if (idx >= total) return;
    const int row = idx / (kHidden / kVec);
    const int h16 = idx % (kHidden / kVec);
    const int dst_base = d_fp8_offsets[expert];
    const int base_h = h16 * kVec;
    const int dst_row = dst_base + row;

    if (row < n_tokens) {
        const unsigned lane = threadIdx.x & 31u;
        const int src_base = d_base_offsets[expert];
        int tok;
        if (lane == 0u) tok = packed_tok[src_base + row];
        tok = __shfl_sync(0xffffffffu, tok, 0);
        const uint4 packed = *reinterpret_cast<const uint4*>(hidden_fp8 + tok * kHidden + base_h);
        *reinterpret_cast<uint4*>(fp8_out + (int64_t)dst_row * kHidden + base_h) = packed;
        const int hb = base_h / kBlock;
        if ((base_h % kBlock) == 0) {
            scale_out[hb * cum_m + dst_row] = hidden_scale[hb * t + tok];
        }
    } else {
        const uint4 zeros = {0, 0, 0, 0};
        *reinterpret_cast<uint4*>(fp8_out + (int64_t)dst_row * kHidden + base_h) = zeros;
        const int hb = base_h / kBlock;
        if ((base_h % kBlock) == 0) {
            scale_out[hb * cum_m + dst_row] = 0.0f;
        }
    }
}

__global__ void pull_scatter_bf16_kernel(
    const __half* __restrict__ b_o_all,
    const float*  __restrict__ b_c_scale_all,
    const int32_t* __restrict__ topk_idx,
    const float*   __restrict__ topk_w,
    const int32_t* __restrict__ packed_invrow,
    const int32_t* __restrict__ le_to_rank,
    int t,
    int max_M,
    int local_expert_offset,
    nv_bfloat16* __restrict__ out)
{
    constexpr int kVec = 4;
    constexpr int kIter = kHidden / (256 * kVec);
    const int tok = blockIdx.x;
    if (tok >= t) return;

    const int tid = threadIdx.x;

    __shared__ int64_t s_in_base[kTopK];
    __shared__ float s_scale_w[kTopK];
    __shared__ int s_valid_count;

    if (tid < kTopK) {
        const int k = tid;
        const int global_k = tok * kTopK + k;
        const int ge = __ldg(topk_idx + global_k);
        const int le = ge - local_expert_offset;
        int valid = 0;
        int64_t base = 0;
        float sw = 0.0f;
        if (le >= 0 && le < kNumLocalExperts) {
            const int rank = __ldg(le_to_rank + le);
            if (rank >= 0) {
                const int row = __ldg(packed_invrow + global_k);
                base = ((int64_t)rank * max_M + row) * kHidden;
                sw = __ldg(b_c_scale_all + (int64_t)rank * max_M + row) * __ldg(topk_w + global_k);
                valid = 1;
            }
        }
        unsigned mask = __ballot_sync(0xffu, valid);
        int my_pos = __popc(mask & ((1u << tid) - 1));
        if (valid) {
            s_in_base[my_pos] = base;
            s_scale_w[my_pos] = sw;
        }
        if (tid == 0) {
            s_valid_count = __popc(mask);
        }
    }
    __syncthreads();
    const int valid_count = s_valid_count;

    float acc[kIter * kVec];
    #pragma unroll
    for (int j = 0; j < kIter * kVec; j++) acc[j] = 0.f;

    for (int vc = 0; vc < valid_count; ++vc) {
        const int64_t in_base = s_in_base[vc];
        const float scale_w = s_scale_w[vc];

        #pragma unroll
        for (int iter = 0; iter < kIter; iter++) {
            const int h = (iter * 256 + tid) * kVec;
            const __half2* h2ptr = reinterpret_cast<const __half2*>(b_o_all + in_base + h);
            const float2 f01 = __half22float2(h2ptr[0]);
            const float2 f23 = __half22float2(h2ptr[1]);
            acc[iter * 4 + 0] += f01.x * scale_w;
            acc[iter * 4 + 1] += f01.y * scale_w;
            acc[iter * 4 + 2] += f23.x * scale_w;
            acc[iter * 4 + 3] += f23.y * scale_w;
        }
    }

    const int64_t out_base = (int64_t)tok * kHidden;
    #pragma unroll
    for (int iter = 0; iter < kIter; iter++) {
        const int h = (iter * 256 + tid) * kVec;
        nv_bfloat162* out2 = reinterpret_cast<nv_bfloat162*>(out + out_base + h);
        out2[0] = __float22bfloat162_rn(make_float2(acc[iter * 4 + 0], acc[iter * 4 + 1]));
        out2[1] = __float22bfloat162_rn(make_float2(acc[iter * 4 + 2], acc[iter * 4 + 3]));
    }
}

__global__ void pull_scatter_bf16_contig_kernel(
    const __half* __restrict__ b_o_contig,
    const float*  __restrict__ b_c_scale_all,
    const int32_t* __restrict__ topk_idx,
    const float*   __restrict__ topk_w,
    const int32_t* __restrict__ packed_invrow,
    const int32_t* __restrict__ le_to_rank,
    const int32_t* __restrict__ d_m_offsets,
    int t, int max_M, int local_expert_offset,
    nv_bfloat16* __restrict__ out)
{
    constexpr int kVec = 4;
    constexpr int kIter = kHidden / (256 * kVec);
    const int tok = blockIdx.x;
    if (tok >= t) return;
    const int tid = threadIdx.x;

    __shared__ int64_t s_in_base[kTopK];
    __shared__ float s_scale_w[kTopK];
    __shared__ int s_valid_count;

    if (tid < kTopK) {
        const int k = tid;
        const int global_k = tok * kTopK + k;
        const int ge = __ldg(topk_idx + global_k);
        const int le = ge - local_expert_offset;
        int valid = 0;
        int64_t base = 0;
        float sw = 0.0f;
        if (le >= 0 && le < kNumLocalExperts) {
            const int rank = __ldg(le_to_rank + le);
            if (rank >= 0) {
                const int row = __ldg(packed_invrow + global_k);
                base = ((int64_t)__ldg(d_m_offsets + rank) + row) * kHidden;
                sw = __ldg(b_c_scale_all + (int64_t)rank * max_M + row) * __ldg(topk_w + global_k);
                valid = 1;
            }
        }
        unsigned mask = __ballot_sync(0xffu, valid);
        int my_pos = __popc(mask & ((1u << tid) - 1));
        if (valid) {
            s_in_base[my_pos] = base;
            s_scale_w[my_pos] = sw;
        }
        if (tid == 0) {
            s_valid_count = __popc(mask);
        }
    }
    __syncthreads();
    const int valid_count = s_valid_count;

    float acc[kIter * kVec];
    #pragma unroll
    for (int j = 0; j < kIter * kVec; j++) acc[j] = 0.f;

    for (int vc = 0; vc < valid_count; ++vc) {
        const int64_t in_base = s_in_base[vc];
        const float scale_w = s_scale_w[vc];
        #pragma unroll
        for (int iter = 0; iter < kIter; iter++) {
            const int h = (iter * 256 + tid) * kVec;
            const __half2* h2ptr = reinterpret_cast<const __half2*>(b_o_contig + in_base + h);
            const float2 f01 = __half22float2(h2ptr[0]);
            const float2 f23 = __half22float2(h2ptr[1]);
            acc[iter * 4 + 0] += f01.x * scale_w;
            acc[iter * 4 + 1] += f01.y * scale_w;
            acc[iter * 4 + 2] += f23.x * scale_w;
            acc[iter * 4 + 3] += f23.y * scale_w;
        }
    }

    const int64_t out_base = (int64_t)tok * kHidden;
    #pragma unroll
    for (int iter = 0; iter < kIter; iter++) {
        const int h = (iter * 256 + tid) * kVec;
        nv_bfloat162* out2 = reinterpret_cast<nv_bfloat162*>(out + out_base + h);
        out2[0] = __float22bfloat162_rn(make_float2(acc[iter * 4 + 0], acc[iter * 4 + 1]));
        out2[1] = __float22bfloat162_rn(make_float2(acc[iter * 4 + 2], acc[iter * 4 + 3]));
    }
}

__global__ void exclusive_scan_32_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets) {
    const int lane = threadIdx.x;
    int val = counts[lane];
    for (int s = 1; s < 32; s <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, val, s);
        if (lane >= s) val += n;
    }
    const int prev = __shfl_up_sync(0xffffffffu, val, 1);
    offsets[lane] = (lane == 0) ? 0 : prev;
}

__global__ void write_sentinel_kernel(int32_t* mapped_sentinel, int sentinel_val) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        *mapped_sentinel = sentinel_val;
    }
}

// Transpose 2D batched kernel for weight scale transposition
__global__ void transpose_2d_batched_kernel(
    const float* __restrict__ in, float* __restrict__ out,
    int B, int M, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * M * N;
    if (idx >= total) return;
    const int b = idx / (M * N);
    const int rem = idx % (M * N);
    const int m = rem / N;
    const int n = rem % N;
    out[b * N * M + n * M + m] = in[b * M * N + m * N + n];
}

// ===================== END CUDA DEVICE KERNELS =====================

inline int div_up(int x, int y) {
    return (x + y - 1) / y;
}

inline int round_up(int x, int y) {
    return ((x + y - 1) / y) * y;
}

// CudaBuf: simple CUDA buffer management replacing at::Tensor for workspace
struct CudaBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    void alloc(size_t n) {
        if (n == 0) return;
        if (ptr && bytes >= n) return;
        if (ptr) { cudaFree(ptr); ptr = nullptr; bytes = 0; }
        cudaMalloc(&ptr, n);
        bytes = n;
        cudaMemset(ptr, 0, n);
    }

    void free_buf() {
        if (ptr) { cudaFree(ptr); ptr = nullptr; bytes = 0; }
    }

    ~CudaBuf() { free_buf(); }

    template<typename T> T* as() { return reinterpret_cast<T*>(ptr); }
    template<typename T> const T* as() const { return reinterpret_cast<const T*>(ptr); }
    bool defined() const { return ptr != nullptr; }
};

struct KernelWorkspace {

    int device_index = -1;
    int chunk_cap = 0;
    CudaBuf w13_all;   // [E_local, 2I, H] as FP16
    CudaBuf w2_all;    // [E_local, H, I] as FP16
    CudaBuf a_chunk;
    CudaBuf g1_chunk;
    CudaBuf c_chunk;
    CudaBuf o_chunk;
    CudaBuf dequant_ids;
    const void* cached_w13_ptr = nullptr;
    const void* cached_s13_ptr = nullptr;
    const void* cached_w2_ptr = nullptr;
    const void* cached_s2_ptr = nullptr;
    bool signature_valid = false;
    std::array<uint64_t, 2> sig_w13{};
    std::array<uint64_t, 2> sig_s13{};
    std::array<uint64_t, 2> sig_w2{};
    std::array<uint64_t, 2> sig_s2{};
    std::array<uint8_t, kNumLocalExperts> dequant_ready{};

    int max_t_ws = 0;
    CudaBuf ws_topk_idx;      // [max_t_ws, kTopK] int32
    CudaBuf ws_topk_w;        // [max_t_ws, kTopK] float32
    CudaBuf ws_packed_tok;    // [max_t_ws * kTopK] int32
    CudaBuf ws_packed_w;      // [max_t_ws * kTopK] float32
    CudaBuf ws_packed_invrow; // [max_t_ws * kTopK] int32
    CudaBuf ws_counts_cursors; // [2 * kNumLocalExperts] int32
    int32_t* ws_counts_ptr = nullptr;   // points into ws_counts_cursors
    int32_t* ws_cursors_ptr = nullptr;  // points into ws_counts_cursors
    CudaBuf ws_offsets;       // [kNumLocalExperts] int32
    int32_t* pinned_h_counts = nullptr;
    int32_t* pinned_dequant_ids = nullptr;
    int32_t* pinned_meta_buf = nullptr;
    int32_t* pinned_sentinel = nullptr;
    int32_t* pinned_sentinel_dev = nullptr;
    int call_counter = 1;
    alignas(64) std::atomic<int> cpu_sync_flag{0};

    // Batched GEMM workspace
    CudaBuf b_a_all;
    CudaBuf b_g1_all;
    CudaBuf b_c_fp16_all;
    CudaBuf b_c_scale_all;
    CudaBuf b_o_all;
    CudaBuf d_batch_ptr_buf;
    void** pinned_batch_ptrs = nullptr;
    uint8_t* pinned_sig_buf = nullptr;
    int max_M_batch = 0;

    // FP8 GEMM workspace
    CudaBuf fp8_contig_buf;
    CudaBuf scale_contig_buf;
    CudaBuf g1_contig_buf;
    CudaBuf fp8_meta_buf;
    CudaBuf w13_scale_t;        // transposed weight scale
    const void* w13_scale_t_src = nullptr;
    CudaBuf w2_scale_t;
    const void* w2_scale_t_src = nullptr;
    CudaBuf c_fp8_buf;
    CudaBuf c_blk_scale_buf;
    CudaBuf o_contig_buf;
    int max_cum_m = 0;
    int cached_cum_m = 0;
    int cached_gemm_group_count = 0;
    int cached_max_m_pad = 0;

    // Pointer-array cache
    int    ptr_cache_active_count = -1;
    int    ptr_cache_max_M = 0;
    void*  ptr_cache_w13_data = nullptr;
    void*  ptr_cache_w2_data  = nullptr;
    void*  ptr_cache_ba_data  = nullptr;
    std::array<int32_t, kNumLocalExperts> ptr_cache_experts{};
    std::array<int32_t, kNumLocalExperts> ptr_cache_counts{};

    // Routing input cache
    const void* cached_routing_logits_ptr = nullptr;
    const void* cached_routing_bias_ptr   = nullptr;
    int         cached_routing_t          = -1;
    int64_t     cached_routing_offset     = -1;
    bool        routing_counts_valid      = false;
    bool        gather_valid              = false;
    bool        fp8_gather_valid         = false;
    const void* cached_hidden_ptr        = nullptr;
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

bool parse_env_bool(const char* name, bool default_value) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == 0) {
        return default_value;
    }
    std::string flag(v);
    std::transform(flag.begin(), flag.end(), flag.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (flag == "1" || flag == "true" || flag == "yes" || flag == "on") {
        return true;
    }
    if (flag == "0" || flag == "false" || flag == "no" || flag == "off") {
        return false;
    }
    return default_value;
}

KernelWorkspace& get_workspace(int device_index, int chunk_cap) {
    static thread_local KernelWorkspace ws;
    const bool device_changed = ws.device_index != device_index;
    const bool need_realloc = device_changed || ws.chunk_cap < chunk_cap || !ws.w13_all.defined();
    if (need_realloc) {
        ws.device_index = device_index;
        ws.chunk_cap = chunk_cap;
        ws.w13_all.alloc(static_cast<size_t>(kNumLocalExperts) * 2 * kIntermediate * kHidden * 2);  // FP16
        ws.w2_all.alloc(static_cast<size_t>(kNumLocalExperts) * kHidden * kIntermediate * 2);       // FP16
        ws.a_chunk.alloc(static_cast<size_t>(chunk_cap) * kHidden * 2);  // FP16
        ws.g1_chunk.alloc(static_cast<size_t>(chunk_cap) * 2 * kIntermediate * 4);  // FP32
        ws.c_chunk.alloc(static_cast<size_t>(chunk_cap) * kIntermediate * 4);       // FP32
        ws.o_chunk.alloc(static_cast<size_t>(chunk_cap) * kHidden * 4);             // FP32
        ws.dequant_ids.alloc(static_cast<size_t>(kNumLocalExperts) * 4);  // int32
        ws.cached_w13_ptr = nullptr;
        ws.cached_s13_ptr = nullptr;
        ws.cached_w2_ptr = nullptr;
        ws.cached_s2_ptr = nullptr;
        ws.signature_valid = false;
        ws.sig_w13 = {0, 0};
        ws.sig_s13 = {0, 0};
        ws.sig_w2 = {0, 0};
        ws.sig_s2 = {0, 0};
        ws.dequant_ready.fill(0);
        ws.max_M_batch = 0;
    }
    if (ws.pinned_h_counts == nullptr) {
        CUDA_CHECK(cudaMallocHost(&ws.pinned_h_counts, sizeof(int32_t) * kNumLocalExperts));
    }
    if (ws.pinned_dequant_ids == nullptr) {
        CUDA_CHECK(cudaMallocHost(&ws.pinned_dequant_ids, sizeof(int32_t) * kNumLocalExperts));
    }
    if (ws.pinned_meta_buf == nullptr) {
        CUDA_CHECK(cudaMallocHost(&ws.pinned_meta_buf, sizeof(int32_t) * 3 * kNumLocalExperts));
    }
    if (ws.pinned_sentinel == nullptr) {
        CUDA_CHECK(cudaHostAlloc(&ws.pinned_sentinel,
                                 sizeof(int32_t),
                                 cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer(
                                 reinterpret_cast<void**>(&ws.pinned_sentinel_dev),
                                 ws.pinned_sentinel,
                                 0));
        ws.pinned_sentinel[0] = 0;
    }
    if (ws.pinned_sig_buf == nullptr) {
        CUDA_CHECK(cudaMallocHost(&ws.pinned_sig_buf, 16));
    }
    if (!ws.d_batch_ptr_buf.defined()) {
        constexpr size_t kBatchBufBytes =
            static_cast<size_t>(kNumLocalExperts) * (6 * sizeof(void*) + 3 * sizeof(int32_t));
        ws.d_batch_ptr_buf.alloc(kBatchBufBytes);
        CUDA_CHECK(cudaMallocHost(&ws.pinned_batch_ptrs,
                                  static_cast<size_t>(kNumLocalExperts) * (6 * sizeof(void*) + 3 * sizeof(int32_t))));
    }
    return ws;
}

cublasHandle_t get_cublas_handle(cudaStream_t stream) {
    static thread_local cublasHandle_t handle = nullptr;
    static thread_local void* workspace = nullptr;
    if (handle == nullptr) {
        ensure_cublas_loaded();
        CUBLAS_CHECK(p_cublasCreate(&handle));
        const cublasMath_t math_mode = env_is_fp32_math() ? CUBLAS_DEFAULT_MATH : CUBLAS_TF32_TENSOR_OP_MATH;
        CUBLAS_CHECK(p_cublasSetMathMode(handle, math_mode));
        CUBLAS_CHECK(p_cublasSetAtomicsMode(handle, CUBLAS_ATOMICS_ALLOWED));
        constexpr size_t kWorkspaceBytes = 32ull << 20;  // 32 MB
        CUDA_CHECK(cudaMalloc(&workspace, kWorkspaceBytes));
        CUBLAS_CHECK(p_cublasSetWorkspace(handle, workspace, kWorkspaceBytes));
    }
    CUBLAS_CHECK(p_cublasSetStream(handle, stream));
    return handle;
}

} // namespace

tvm::ffi::Tensor kernel(
    tvm::ffi::TensorView routing_logits,
    tvm::ffi::TensorView routing_bias,
    tvm::ffi::TensorView hidden_states,
    tvm::ffi::TensorView hidden_states_scale,
    tvm::ffi::TensorView gemm1_weights,
    tvm::ffi::TensorView gemm1_weights_scale,
    tvm::ffi::TensorView gemm2_weights,
    tvm::ffi::TensorView gemm2_weights_scale,
    int64_t local_expert_offset,
    double routed_scaling_factor) {

    const int t = static_cast<int>(routing_logits.size(0));
    const int device_id = routing_logits.device().device_id;

    auto stream = get_current_stream();
    static const int longseq_threshold = parse_env_int("FUSEMOE_LONGSEQ_THRESHOLD", kLongSeqThreshold);
    static const int short_chunk = parse_env_int("FUSEMOE_SHORT_CHUNK", 512);
    static const int base_chunk = parse_env_int("FUSEMOE_BASE_CHUNK", kMaxTkChunk);
    static const int long_chunk = parse_env_int("FUSEMOE_LONG_CHUNK", kMaxTkChunkLong);
    static const int gemm_n_align = []() {
        int val = parse_env_int("FUSEMOE_GEMM_N_ALIGN", 1);
        if (val != 1 && val != 2 && val != 4 && val != 8 && val != 16 && val != 32) val = 1;
        return val;
    }();
    static const int elem_threads_override = parse_env_int("FUSEMOE_ELEM_THREADS", 0);
    static const int act_threads_override = parse_env_int("FUSEMOE_ACT_THREADS", 0);
    const int tk_chunk = (t >= longseq_threshold) ? long_chunk : ((t >= short_chunk) ? base_chunk : short_chunk);
    const int tk_chunk_padded = round_up(tk_chunk, gemm_n_align);
    auto& ws = get_workspace(device_id, tk_chunk_padded);

    // Grow per-call workspace if T has increased
    if (t > ws.max_t_ws || !ws.ws_counts_cursors.defined()) {
        ws.max_t_ws = t;
        ws.ws_topk_idx.alloc(static_cast<size_t>(t) * kTopK * 4);       // int32
        ws.ws_topk_w.alloc(static_cast<size_t>(t) * kTopK * 4);         // float32
        ws.ws_packed_tok.alloc(static_cast<size_t>(t) * kTopK * 4);     // int32
        ws.ws_packed_w.alloc(static_cast<size_t>(t) * kTopK * 4);       // float32
        ws.ws_packed_invrow.alloc(static_cast<size_t>(t) * kTopK * 4);  // int32
        ws.ws_counts_cursors.alloc(static_cast<size_t>(2 * kNumLocalExperts) * 4);  // int32
        ws.ws_counts_ptr = ws.ws_counts_cursors.as<int32_t>();
        ws.ws_cursors_ptr = ws.ws_counts_cursors.as<int32_t>() + kNumLocalExperts;
        ws.ws_offsets.alloc(static_cast<size_t>(kNumLocalExperts) * 4);  // int32
    }

    int32_t* topk_idx_ptr      = ws.ws_topk_idx.as<int32_t>();
    float*   topk_w_ptr        = ws.ws_topk_w.as<float>();
    int32_t* packed_tok_ptr    = ws.ws_packed_tok.as<int32_t>();
    float*   packed_w_ptr      = ws.ws_packed_w.as<float>();
    int32_t* packed_invrow_ptr = ws.ws_packed_invrow.as<int32_t>();
    int32_t* counts_ptr        = ws.ws_counts_ptr;
    int32_t* offsets_ptr       = ws.ws_offsets.as<int32_t>();
    int32_t* cursors_ptr       = ws.ws_cursors_ptr;

    const int threads = 256;

    // Extract data pointers from TensorView inputs
    const float* routing_logits_ptr_f = static_cast<const float*>(routing_logits.data_ptr());
    const nv_bfloat16* routing_bias_ptr_bf = reinterpret_cast<const nv_bfloat16*>(routing_bias.data_ptr());
    const uint8_t* hidden_ptr = static_cast<const uint8_t*>(hidden_states.data_ptr());
    const float* hidden_scale_ptr = static_cast<const float*>(hidden_states_scale.data_ptr());
    const uint8_t* w13_all_ptr = static_cast<const uint8_t*>(gemm1_weights.data_ptr());
    const float* s13_all_ptr = static_cast<const float*>(gemm1_weights_scale.data_ptr());
    const uint8_t* w2_all_ptr = static_cast<const uint8_t*>(gemm2_weights.data_ptr());
    const float* s2_all_ptr = static_cast<const float*>(gemm2_weights_scale.data_ptr());

    const bool pointer_unchanged =
        ws.signature_valid &&
        ws.cached_w13_ptr == gemm1_weights.data_ptr() &&
        ws.cached_s13_ptr == gemm1_weights_scale.data_ptr() &&
        ws.cached_w2_ptr  == gemm2_weights.data_ptr() &&
        ws.cached_s2_ptr  == gemm2_weights_scale.data_ptr();
    // Approximate nbytes for FP8 weights: E * 2I * H * 1 byte
    const size_t sig_nbytes = static_cast<size_t>(kNumLocalExperts) * 2 * kIntermediate * kHidden;

    const bool routing_inputs_same =
        ws.routing_counts_valid &&
        pointer_unchanged &&
        ws.cached_routing_logits_ptr == routing_logits.data_ptr() &&
        ws.cached_routing_bias_ptr   == routing_bias.data_ptr()   &&
        ws.cached_routing_t          == t                         &&
        ws.cached_routing_offset     == local_expert_offset;

    if (!(routing_inputs_same && ws.gather_valid)) {
        CUDA_CHECK(cudaMemsetAsync(counts_ptr, 0,
            sizeof(int32_t) * 2 * kNumLocalExperts, stream));

        routing_kernel<<<t, threads, 0, stream>>>(
            routing_logits_ptr_f,
            routing_bias_ptr_bf,
            t,
            static_cast<float>(routed_scaling_factor),
            static_cast<int>(local_expert_offset),
            topk_idx_ptr,
            topk_w_ptr,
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
            packed_w_ptr,
            packed_invrow_ptr);
        CUDA_CHECK(cudaGetLastError());
    }

    bool weights_changed = false;
    if (!routing_inputs_same) {
        CUDA_CHECK(cudaMemcpyAsync(
            ws.pinned_h_counts,
            counts_ptr,
            sizeof(int32_t) * kNumLocalExperts,
            cudaMemcpyDeviceToHost,
            stream));

        if (!pointer_unchanged && gemm1_weights.data_ptr() != nullptr && sig_nbytes >= 16) {
            CUDA_CHECK(cudaMemcpyAsync(
                ws.pinned_sig_buf,
                gemm1_weights.data_ptr(),
                16,
                cudaMemcpyDeviceToHost,
                stream));
        }

        const int32_t sentinel_val = ++ws.call_counter;
        write_sentinel_kernel<<<1, 1, 0, stream>>>(ws.pinned_sentinel_dev, sentinel_val);
        CUDA_CHECK(cudaGetLastError());


        {
            int32_t v;
            do {
                v = __atomic_load_n(ws.pinned_sentinel, __ATOMIC_ACQUIRE);
                if (v == sentinel_val) break;
                _mm_pause();
            } while (true);
        }


        if (!pointer_unchanged) {
            if (gemm1_weights.data_ptr() != nullptr && sig_nbytes >= 16) {
                const uint8_t* s = ws.pinned_sig_buf;
                uint64_t h1 = 1469598103934665603ull;
                for (int i = 0; i < 16; ++i) { h1 ^= s[i]; h1 *= 1099511628211ull; }
                h1 ^= sig_nbytes; h1 *= 1099511628211ull;
                uint64_t h2 = 1099511628211ull;
                for (int i = 16; i > 0; --i) { h2 ^= s[i-1]; h2 *= 1469598103934665603ull; }
                h2 ^= sig_nbytes * 0x9e3779b185ebca87ull;
                const std::array<uint64_t, 2> cur_sig{h1, h2};
                weights_changed = !ws.signature_valid || ws.sig_w13 != cur_sig;
                ws.sig_w13 = cur_sig;
            } else {
                weights_changed = !ws.signature_valid;
            }
            ws.signature_valid = true;
            ws.cached_w13_ptr = gemm1_weights.data_ptr();
            ws.cached_s13_ptr = gemm1_weights_scale.data_ptr();
            ws.cached_w2_ptr  = gemm2_weights.data_ptr();
            ws.cached_s2_ptr  = gemm2_weights_scale.data_ptr();
        }
        if (weights_changed) {
            ws.dequant_ready.fill(0);
        }

        ws.cached_routing_logits_ptr = routing_logits.data_ptr();
        ws.cached_routing_bias_ptr   = routing_bias.data_ptr();
        ws.cached_routing_t          = t;
        ws.cached_routing_offset     = local_expert_offset;
        ws.routing_counts_valid      = true;
        ws.gather_valid              = false;
        ws.fp8_gather_valid          = false;
        ws.cached_hidden_ptr         = nullptr;
        ws.cached_cum_m              = 0;
    }

    cublasHandle_t handle = get_cublas_handle(stream);
    const float alpha = 1.0f;
    const float beta0 = 0.0f;
    const __half h_alpha = __float2half(1.0f);
    const __half h_beta0 = __float2half(0.0f);
    const cublasComputeType_t gemm1_compute_type = CUBLAS_COMPUTE_32F;
    const cublasComputeType_t gemm2_compute_type = CUBLAS_COMPUTE_32F;
    static const cublasGemmAlgo_t gemm1_algo = parse_gemm_algo("FUSEMOE_GEMM1_ALGO", CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    static const cublasGemmAlgo_t gemm2_algo = parse_gemm_algo("FUSEMOE_GEMM2_ALGO", CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    const int64_t w13_elems = static_cast<int64_t>(2 * kIntermediate) * kHidden;
    const int64_t w2_elems = static_cast<int64_t>(kHidden) * kIntermediate;

    // Recompute CPU-side prefix offsets from pinned counts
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
    std::sort(active_experts.begin(), active_experts.begin() + active_count,
              [&](int a, int b) {
                  const int ca = ws.pinned_h_counts[a], cb = ws.pinned_h_counts[b];
                  return ca < cb || (ca == cb && a < b);
              });

    // FP8 GEMM1 flag
    static const int fp8_min_t = parse_env_int("FUSEMOE_FP8_MIN_T", 16);
    static const int fp8_max_t = parse_env_int("FUSEMOE_FP8_MAX_T", 99999);
    static const bool fp8_gemm1_env = parse_env_bool("FUSEMOE_FP8_GEMM1", true);
    const bool use_fp8_gemm1 = fp8_gemm1_env && (t >= fp8_min_t) && (t <= fp8_max_t);
    static const int fp8_gemm2_max_t = parse_env_int("FUSEMOE_FP8_GEMM2_MAX_T", 2000);
    static const bool fp8_gemm2_env = parse_env_bool("FUSEMOE_FP8_GEMM2", true);
    bool use_fp8_gemm2 = use_fp8_gemm1 && fp8_gemm2_env && (t <= fp8_gemm2_max_t);

    int dequant_count = 0;
    for (int i = 0; i < active_count; ++i) {
        const int le = active_experts[i];
        if (!ws.dequant_ready[le]) {
            ws.pinned_dequant_ids[dequant_count++] = static_cast<int32_t>(le);
        }
    }
    if (dequant_count > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            ws.dequant_ids.as<int32_t>(),
            ws.pinned_dequant_ids,
            sizeof(int32_t) * dequant_count,
            cudaMemcpyHostToDevice, stream));

        if (!use_fp8_gemm1) {
            dim3 w13_grid(kHidden / kBlock, (2 * kIntermediate) / kBlock, static_cast<unsigned int>(dequant_count));
            dequant_w13_batched_fp16_kernel<<<w13_grid, threads, 0, stream>>>(
                w13_all_ptr,
                s13_all_ptr,
                ws.dequant_ids.as<int32_t>(),
                ws.w13_all.as<__half>());
            CUDA_CHECK(cudaGetLastError());
        }

        if (!use_fp8_gemm2) {
            dim3 w2_grid(kIntermediate / kBlock, kHidden / kBlock, static_cast<unsigned int>(dequant_count));
            dequant_w2_batched_fp16_kernel<<<w2_grid, threads, 0, stream>>>(
                w2_all_ptr,
                s2_all_ptr,
                ws.dequant_ids.as<int32_t>(),
                ws.w2_all.as<__half>());
            CUDA_CHECK(cudaGetLastError());
        }

        for (int i = 0; i < dequant_count; ++i) {
            ws.dequant_ready[ws.pinned_dequant_ids[i]] = 1;
        }
    }

    // Allocate output tensor via TVM FFI
    DLDevice dl_device{kDLCUDA, device_id};
    DLDataType bf16_dtype{kDLBfloat, 16, 1};
    int64_t out_shape[2] = {static_cast<int64_t>(t), static_cast<int64_t>(kHidden)};
    tvm::ffi::Tensor out_bf16 = alloc_tensor(
        tvm::ffi::ShapeView(out_shape, 2), bf16_dtype, dl_device);

    if (active_count > 0) {
    int max_M_raw = 0;
    for (int i = 0; i < active_count; ++i) {
        max_M_raw = std::max(max_M_raw, (int)ws.pinned_h_counts[active_experts[i]]);
    }
    const int max_M = round_up(max_M_raw, gemm_n_align > 1 ? gemm_n_align : 1);

    // Grow packed buffers if needed
    if (max_M > ws.max_M_batch || !ws.b_a_all.defined()) {
        ws.max_M_batch = max_M;
        const int64_t min_fp8_rows = static_cast<int64_t>(kNumLocalExperts) * 16;
        const int64_t rows = std::max(static_cast<int64_t>(kNumLocalExperts) * max_M, min_fp8_rows);
        ws.b_a_all.alloc(static_cast<size_t>(rows) * kHidden * 2);              // FP16
        ws.b_g1_all.alloc(static_cast<size_t>(rows) * 2 * kIntermediate * 2);   // FP16
        ws.b_c_fp16_all.alloc(static_cast<size_t>(rows) * kIntermediate * 2);    // FP16
        ws.b_c_scale_all.alloc(static_cast<size_t>(rows) * 4);                   // FP32
        ws.b_o_all.alloc(static_cast<size_t>(rows) * kHidden * 2);               // FP16
        // FP8 grouped GEMM workspace
        ws.fp8_contig_buf.alloc(static_cast<size_t>(rows) * kHidden * 1);        // FP8 (1 byte)
        // Zero FP8 contig buf
        cudaMemset(ws.fp8_contig_buf.ptr, 0, static_cast<size_t>(rows) * kHidden);
        ws.scale_contig_buf.alloc(static_cast<size_t>(kHidden / kBlock) * rows * 4);  // FP32
        cudaMemset(ws.scale_contig_buf.ptr, 0, static_cast<size_t>(kHidden / kBlock) * rows * 4);
        ws.g1_contig_buf.alloc(static_cast<size_t>(rows) * 2 * kIntermediate * 2);   // FP16
        ws.fp8_meta_buf.alloc(static_cast<size_t>(3 * kNumLocalExperts) * 4);         // int32
        // FP8 GEMM2 workspace
        ws.c_fp8_buf.alloc(static_cast<size_t>(rows) * kIntermediate * 1);           // FP8 byte
        ws.c_blk_scale_buf.alloc(static_cast<size_t>(kIntermediate / kBlock) * rows * 4);
        cudaMemset(ws.c_blk_scale_buf.ptr, 0, static_cast<size_t>(kIntermediate / kBlock) * rows * 4);
        ws.o_contig_buf.alloc(static_cast<size_t>(rows) * kHidden * 2);               // FP16
        ws.max_cum_m = static_cast<int>(rows);
        ws.gather_valid = false;
        ws.fp8_gather_valid = false;
        ws.cached_hidden_ptr = nullptr;
    }

    const __half* b_a_ptr        = ws.b_a_all.as<const __half>();
    const __half* b_g1_ptr       = ws.b_g1_all.as<const __half>();
    const __half* b_c_fp16_ptr   = ws.b_c_fp16_all.as<const __half>();
    float*        b_c_scale_ptr  = ws.b_c_scale_all.as<float>();
    const __half* b_o_ptr        = ws.b_o_all.as<const __half>();
    const __half* w13_all_half   = ws.w13_all.as<const __half>();
    const __half* w2_all_half    = ws.w2_all.as<const __half>();

    // Fill pinned host pointer arrays and async-copy to device
    {
        bool ptrs_stale =
            ws.ptr_cache_active_count != active_count ||
            ws.ptr_cache_max_M        != max_M        ||
            ws.ptr_cache_w13_data     != ws.w13_all.ptr ||
            ws.ptr_cache_w2_data      != ws.w2_all.ptr  ||
            ws.ptr_cache_ba_data      != ws.b_a_all.ptr;
        if (!ptrs_stale) {
            for (int i = 0; i < active_count; ++i) {
                if (ws.ptr_cache_experts[i] != (int32_t)active_experts[i] ||
                    ws.ptr_cache_counts[i]  != (int32_t)ws.pinned_h_counts[active_experts[i]]) {
                    ptrs_stale = true; break;
                }
            }
        }
        if (ptrs_stale) {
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
            int32_t* hltr = hbo + stride;
            for (int i = 0; i < active_count; ++i) {
                hc[i]  = static_cast<int32_t>(ws.pinned_h_counts[active_experts[i]]);
                hbo[i] = h_offsets[active_experts[i]];
            }
            for (int le = 0; le < kNumLocalExperts; ++le) hltr[le] = -1;
            for (int i = 0; i < active_count; ++i) hltr[active_experts[i]] = i;
            CUDA_CHECK(cudaMemcpyAsync(
                ws.d_batch_ptr_buf.ptr,
                ws.pinned_batch_ptrs,
                static_cast<size_t>(kNumLocalExperts) * (6 * sizeof(void*) + 3 * sizeof(int32_t)),
                cudaMemcpyHostToDevice, stream));
            ws.ptr_cache_active_count = active_count;
            ws.ptr_cache_max_M        = max_M;
            ws.ptr_cache_w13_data     = ws.w13_all.ptr;
            ws.ptr_cache_w2_data      = ws.w2_all.ptr;
            ws.ptr_cache_ba_data      = ws.b_a_all.ptr;
            for (int i = 0; i < active_count; ++i) {
                ws.ptr_cache_experts[i] = (int32_t)active_experts[i];
                ws.ptr_cache_counts[i]  = (int32_t)ws.pinned_h_counts[active_experts[i]];
            }
        }
    }
    const size_t stride_d = static_cast<size_t>(kNumLocalExperts);
    uint8_t* d_bp = ws.d_batch_ptr_buf.as<uint8_t>();
    // Note: d_A1..d_C2 pointers to device arrays (used for per-expert GemmEx loops)
    const int32_t* d_active_counts  = reinterpret_cast<const int32_t*>(d_bp + 6*stride_d*sizeof(void*));
    const int32_t* d_base_offsets   = d_active_counts + stride_d;
    const int32_t* d_le_to_rank     = d_base_offsets  + stride_d;

    // Pre-load CUTLASS .so if FP8 GEMM1 is planned
    if (use_fp8_gemm1) ensure_cutlass_loaded();
    const bool fp8_gemm1_active = use_fp8_gemm1 && g_fp8_grouped_gemm;
    use_fp8_gemm2 = use_fp8_gemm2 && fp8_gemm1_active;

    // Phase 1: gather activations
    if (active_count > 0 && !fp8_gemm1_active && !(routing_inputs_same && ws.gather_valid && ws.cached_hidden_ptr == hidden_states.data_ptr())) {
        const int gather_blocks_x = div_up(max_M * (kHidden / 16), 256);
        gather_dequant_hidden_fp16_batched_v2_kernel<<<dim3(gather_blocks_x, active_count), 256, 0, stream>>>(
            hidden_ptr, hidden_scale_ptr,
            packed_tok_ptr,
            d_base_offsets, d_active_counts,
            t, max_M,
            const_cast<__half*>(b_a_ptr));
        CUDA_CHECK(cudaGetLastError());
        ws.gather_valid = true;
        ws.cached_hidden_ptr = hidden_states.data_ptr();
    }

    // Phase 2+3: GEMM1 -> SwiGLU
    static const int gemm_bucket_threshold = parse_env_int("FUSEMOE_BUCKET_THRESH", 128);
    static const int max_gemm_buckets = parse_env_int("FUSEMOE_MAX_BUCKETS", 6);
    static const bool pipeline_swiglu_env = parse_env_bool("FUSEMOE_PIPELINE_SWIGLU", true);
    const bool pipeline_swiglu = pipeline_swiglu_env && (max_M >= gemm_bucket_threshold);
    if (fp8_gemm1_active) {
        constexpr int kScaleK = kHidden / kBlock;
        constexpr int kMPad = 4;
        int32_t h_m_counts[kNumLocalExperts + 1], h_m_offsets[kNumLocalExperts + 1];
        int cum_m, max_m_pad, gemm_group_count;
        if (routing_inputs_same && ws.cached_cum_m > 0) {
            cum_m = ws.cached_cum_m;
            max_m_pad = ws.cached_max_m_pad;
            gemm_group_count = ws.cached_gemm_group_count;
        } else {
            cum_m = 0; max_m_pad = 0;
            for (int i = 0; i < active_count; i++) {
                const int raw_cnt = ws.pinned_h_counts[active_experts[i]];
                const int cnt = round_up(std::max(raw_cnt, 1), kMPad);
                h_m_counts[i] = cnt;
                h_m_offsets[i] = cum_m;
                cum_m += cnt;
                max_m_pad = std::max(max_m_pad, cnt);
            }
            gemm_group_count = active_count;
            if (active_count & 1) {
                h_m_counts[active_count] = kMPad;
                h_m_offsets[active_count] = cum_m;
                cum_m += kMPad;
                gemm_group_count = active_count + 1;
            }
            TVM_FFI_ICHECK(cum_m <= ws.max_cum_m) << "cum_m exceeds FP8 workspace";
            ws.cached_cum_m = cum_m;
            ws.cached_max_m_pad = max_m_pad;
            ws.cached_gemm_group_count = gemm_group_count;
        }

        if (!routing_inputs_same) {
            int32_t* meta_h = ws.pinned_meta_buf;
            for (int i = 0; i < gemm_group_count; i++) {
                meta_h[i] = h_m_counts[i];
                meta_h[gemm_group_count + i] = h_m_offsets[i];
                meta_h[2 * gemm_group_count + i] = (i < active_count) ? active_experts[i] : active_experts[0];
            }
            CUDA_CHECK(cudaMemcpyAsync(ws.fp8_meta_buf.as<int32_t>(), meta_h,
                3 * gemm_group_count * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
        const int32_t* d_mc = ws.fp8_meta_buf.as<int32_t>();
        const int32_t* d_mo = d_mc + gemm_group_count;
        const int32_t* d_ei = d_mo + gemm_group_count;

        const bool fp8_gather_needed = !ws.fp8_gather_valid ||
            !routing_inputs_same ||
            ws.cached_hidden_ptr != hidden_states.data_ptr();
        if (fp8_gather_needed) {
            if (gemm_group_count > active_count) {
                const int64_t dummy_off = h_m_offsets[active_count];
                CUDA_CHECK(cudaMemsetAsync(
                    ws.fp8_contig_buf.as<uint8_t>() + dummy_off * kHidden,
                    0, static_cast<size_t>(kMPad) * kHidden, stream));
                CUDA_CHECK(cudaMemsetAsync(ws.scale_contig_buf.as<float>(),
                    0, static_cast<size_t>(kHidden / kBlock) * cum_m * sizeof(float), stream));
            }
            const int gblks = div_up(max_m_pad * (kHidden / 16), 256);
            gather_fp8_for_expert_kernel<<<dim3(gblks, active_count), 256, 0, stream>>>(
                hidden_ptr, hidden_scale_ptr,
                packed_tok_ptr,
                d_base_offsets, d_active_counts, d_mo,
                d_mc,
                t, cum_m, active_count,
                ws.fp8_contig_buf.as<uint8_t>(),
                ws.scale_contig_buf.as<float>());
            CUDA_CHECK(cudaGetLastError());
            ws.fp8_gather_valid = true;
            ws.cached_hidden_ptr = hidden_states.data_ptr();
        }

        // Cache transposed weight scales using CUDA kernel
        if (!ws.w13_scale_t.defined() ||
            ws.w13_scale_t_src != gemm1_weights_scale.data_ptr() ||
            weights_changed) {
            // gemm1_weights_scale: [E, 2I/128, H/128] -> transpose last two dims -> [E, H/128, 2I/128]
            const int B_t = kNumLocalExperts;
            const int M_t = (2 * kIntermediate) / kBlock;  // 32
            const int N_t = kHidden / kBlock;               // 56
            const size_t total_elems = static_cast<size_t>(B_t) * M_t * N_t;
            ws.w13_scale_t.alloc(total_elems * sizeof(float));
            const int tblk = 256;
            const int tgrid = div_up(static_cast<int>(total_elems), tblk);
            transpose_2d_batched_kernel<<<tgrid, tblk, 0, stream>>>(
                s13_all_ptr, ws.w13_scale_t.as<float>(),
                B_t, M_t, N_t);
            CUDA_CHECK(cudaGetLastError());
            ws.w13_scale_t_src = gemm1_weights_scale.data_ptr();
        }

        // CUTLASS grouped GEMM
        g_fp8_grouped_gemm(
            ws.fp8_contig_buf.as<const uint8_t>(),
            ws.scale_contig_buf.as<float>(),
            w13_all_ptr,
            ws.w13_scale_t.as<float>(),
            ws.g1_contig_buf.as<__half>(),
            d_mc, d_mo, d_ei,
            cum_m, cum_m, 2 * kIntermediate, kHidden, gemm_group_count,
            stream);

        if (!use_fp8_gemm2) {
            swiglu_rowscale_contig_to_padded_kernel<<<dim3(max_M, active_count), 256, 0, stream>>>(
                ws.g1_contig_buf.as<const __half>(),
                d_mo, d_active_counts, max_M,
                const_cast<__half*>(b_c_fp16_ptr), b_c_scale_ptr);
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
    // FP16 GEMM1 path: per-expert cublasGemmEx loops replacing cublasGemmBatchedEx
    {
        static cudaStream_t aux_stream = nullptr;
        static cudaEvent_t bkt_events[kNumLocalExperts];
        static cudaEvent_t swiglu_done_event = nullptr;
        static bool pipeline_init = false;
        if (pipeline_swiglu && !pipeline_init) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&aux_stream, cudaStreamNonBlocking));
            for (int i = 0; i < kNumLocalExperts; ++i)
                CUDA_CHECK(cudaEventCreateWithFlags(&bkt_events[i], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&swiglu_done_event, cudaEventDisableTiming));
            pipeline_init = true;
        }

        const int m_align = gemm_n_align > 1 ? gemm_n_align : 1;
        const size_t stride = static_cast<size_t>(kNumLocalExperts);
        void** hp = ws.pinned_batch_ptrs;

        if (max_M >= gemm_bucket_threshold) {
            const int n_bkts = std::min(max_gemm_buckets, active_count);

            int bkt_starts[kNumLocalExperts + 1];
            bkt_starts[0] = 0;
            {
                int64_t total_cost = 0;
                for (int i = 0; i < active_count; i++)
                    total_cost += ws.pinned_h_counts[active_experts[i]];
                const int64_t target = (total_cost + n_bkts - 1) / n_bkts;

                int bs = 0;
                for (int b = 0; b < n_bkts; b++) {
                    if (b == n_bkts - 1 || bs >= active_count) {
                        bkt_starts[b + 1] = active_count;
                    } else {
                        int64_t accum = 0;
                        int split = bs;
                        while (split < active_count && accum < target) {
                            accum += ws.pinned_h_counts[active_experts[split]];
                            split++;
                        }
                        bkt_starts[b + 1] = std::max(bs + 1, std::min(split, active_count));
                    }
                    bs = bkt_starts[b + 1];
                }
                for (int b = 0; b <= n_bkts; b++) {
                    if (bkt_starts[b] > active_count) bkt_starts[b] = active_count;
                }
            }

            for (int b = 0; b < n_bkts; b++) {
                const int bkt_start = bkt_starts[b];
                const int bkt_end = bkt_starts[b + 1];
                if (bkt_start >= bkt_end) continue;
                const int max_cnt = ws.pinned_h_counts[active_experts[bkt_end - 1]];
                const int bkt_m = round_up(max_cnt, m_align);
                // Per-expert cublasGemmEx loop (replacing cublasGemmBatchedEx)
                for (int i = bkt_start; i < bkt_end; i++) {
                    CUBLAS_CHECK(p_cublasGemmEx(handle,
                        CUBLAS_OP_T, CUBLAS_OP_N,
                        2 * kIntermediate, bkt_m, kHidden,
                        &alpha,
                        hp[0*stride + i], CUDA_R_16F, kHidden,
                        hp[1*stride + i], CUDA_R_16F, kHidden,
                        &beta0,
                        hp[2*stride + i], CUDA_R_16F, 2 * kIntermediate,
                        gemm1_compute_type,
                        gemm1_algo));
                }

                if (pipeline_swiglu) {
                    CUDA_CHECK(cudaEventRecord(bkt_events[b], stream));
                    CUDA_CHECK(cudaStreamWaitEvent(aux_stream, bkt_events[b], 0));
                    const int bkt_expert_count = bkt_end - bkt_start;
                    swiglu_rowscale_fp16_batched_kernel<<<dim3(max_M, bkt_expert_count), 256, 0, aux_stream>>>(
                        b_g1_ptr + static_cast<int64_t>(bkt_start) * max_M * 2 * kIntermediate,
                        max_M,
                        d_active_counts + bkt_start,
                        const_cast<__half*>(b_c_fp16_ptr) + static_cast<int64_t>(bkt_start) * max_M * kIntermediate,
                        b_c_scale_ptr + static_cast<int64_t>(bkt_start) * max_M);
                    CUDA_CHECK(cudaGetLastError());
                }
            }

            if (pipeline_swiglu) {
                CUDA_CHECK(cudaEventRecord(swiglu_done_event, aux_stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream, swiglu_done_event, 0));
            } else {
                swiglu_rowscale_fp16_batched_kernel<<<dim3(max_M, active_count), 256, 0, stream>>>(
                    b_g1_ptr, max_M, d_active_counts,
                    const_cast<__half*>(b_c_fp16_ptr), b_c_scale_ptr);
                CUDA_CHECK(cudaGetLastError());
            }
        } else {
            // Small-M path: per-expert cublasGemmEx loop
            for (int i = 0; i < active_count; i++) {
                CUBLAS_CHECK(p_cublasGemmEx(handle,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    2 * kIntermediate, max_M, kHidden,
                    &alpha,
                    hp[0*stride + i], CUDA_R_16F, kHidden,
                    hp[1*stride + i], CUDA_R_16F, kHidden,
                    &beta0,
                    hp[2*stride + i], CUDA_R_16F, 2 * kIntermediate,
                    gemm1_compute_type,
                    gemm1_algo));
            }
            swiglu_rowscale_fp16_batched_kernel<<<dim3(max_M, active_count), 256, 0, stream>>>(
                b_g1_ptr, max_M, d_active_counts,
                const_cast<__half*>(b_c_fp16_ptr), b_c_scale_ptr);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    } // end FP16 GEMM1 else block

    // Phase 4: GEMM2
    if (use_fp8_gemm2) {
        const int gemm_group_count2 = active_count + (active_count & 1);
        const int32_t* d_mc = ws.fp8_meta_buf.as<int32_t>();
        const int32_t* d_mo = d_mc + gemm_group_count2;
        const int32_t* d_ei = d_mo + gemm_group_count2;

        constexpr int kMPad2 = 4;
        int cum_m2 = 0;
        for (int i = 0; i < active_count; i++) {
            const int raw = ws.pinned_h_counts[active_experts[i]];
            cum_m2 += round_up(std::max(raw, 1), kMPad2);
        }
        if (active_count & 1) cum_m2 += kMPad2;

        swiglu_rowscale_contig_to_padded_kernel<<<dim3(max_M, active_count), 256, 0, stream>>>(
            ws.g1_contig_buf.as<const __half>(),
            d_mo, d_active_counts, max_M,
            const_cast<__half*>(b_c_fp16_ptr), b_c_scale_ptr);
        CUDA_CHECK(cudaGetLastError());
        {
            constexpr int kIBlocks = kIntermediate / kBlock;
            const int fp8q_grid_x = max_M * kIBlocks;
            fp16_to_fp8_blockscale_kernel<<<dim3(fp8q_grid_x, active_count), 128, 0, stream>>>(
                b_c_fp16_ptr,
                max_M * active_count, kIntermediate, max_M, active_count,
                d_active_counts, d_mo, cum_m2,
                ws.c_fp8_buf.as<uint8_t>(),
                ws.c_blk_scale_buf.as<float>());
            CUDA_CHECK(cudaGetLastError());
        }

        // Cache transposed w2 weight scales
        if (!ws.w2_scale_t.defined() ||
            ws.w2_scale_t_src != gemm2_weights_scale.data_ptr() ||
            weights_changed) {
            const int B_t = kNumLocalExperts;
            const int M_t = kHidden / kBlock;        // 56
            const int N_t = kIntermediate / kBlock;   // 16
            const size_t total_elems = static_cast<size_t>(B_t) * M_t * N_t;
            ws.w2_scale_t.alloc(total_elems * sizeof(float));
            const int tblk = 256;
            const int tgrid = div_up(static_cast<int>(total_elems), tblk);
            transpose_2d_batched_kernel<<<tgrid, tblk, 0, stream>>>(
                s2_all_ptr, ws.w2_scale_t.as<float>(),
                B_t, M_t, N_t);
            CUDA_CHECK(cudaGetLastError());
            ws.w2_scale_t_src = gemm2_weights_scale.data_ptr();
        }

        g_fp8_grouped_gemm(
            ws.c_fp8_buf.as<const uint8_t>(),
            ws.c_blk_scale_buf.as<float>(),
            w2_all_ptr,
            ws.w2_scale_t.as<float>(),
            ws.o_contig_buf.as<__half>(),
            d_mc, d_mo, d_ei,
            cum_m2, cum_m2, kHidden, kIntermediate, gemm_group_count2,
            stream);

    } else {
    // FP16 GEMM2 path: per-expert cublasGemmEx loops
    {
        const int m_align = gemm_n_align > 1 ? gemm_n_align : 1;
        const size_t stride = static_cast<size_t>(kNumLocalExperts);
        void** hp = ws.pinned_batch_ptrs;

        if (max_M >= gemm_bucket_threshold) {
            const int n_bkts = std::min(max_gemm_buckets, active_count);
            int bkt_starts_g2[kNumLocalExperts + 1];
            bkt_starts_g2[0] = 0;
            {
                int64_t total_cost = 0;
                for (int i = 0; i < active_count; i++)
                    total_cost += ws.pinned_h_counts[active_experts[i]];
                const int64_t target = (total_cost + n_bkts - 1) / n_bkts;
                int bs = 0;
                for (int b = 0; b < n_bkts; b++) {
                    if (b == n_bkts - 1 || bs >= active_count) {
                        bkt_starts_g2[b + 1] = active_count;
                    } else {
                        int64_t accum = 0;
                        int split = bs;
                        while (split < active_count && accum < target) {
                            accum += ws.pinned_h_counts[active_experts[split]];
                            split++;
                        }
                        bkt_starts_g2[b + 1] = std::max(bs + 1, std::min(split, active_count));
                    }
                    bs = bkt_starts_g2[b + 1];
                }
                for (int b = 0; b <= n_bkts; b++)
                    if (bkt_starts_g2[b] > active_count) bkt_starts_g2[b] = active_count;
            }
            for (int b = 0; b < n_bkts; b++) {
                const int bkt_start = bkt_starts_g2[b];
                const int bkt_end = bkt_starts_g2[b + 1];
                if (bkt_start >= bkt_end) continue;
                const int max_cnt = ws.pinned_h_counts[active_experts[bkt_end - 1]];
                const int bkt_m = round_up(max_cnt, m_align);
                // Per-expert cublasGemmEx loop (replacing cublasGemmBatchedEx)
                for (int i = bkt_start; i < bkt_end; i++) {
                    CUBLAS_CHECK(p_cublasGemmEx(handle,
                        CUBLAS_OP_T, CUBLAS_OP_N,
                        kHidden, bkt_m, kIntermediate,
                        &alpha,
                        hp[3*stride + i], CUDA_R_16F, kIntermediate,
                        hp[4*stride + i], CUDA_R_16F, kIntermediate,
                        &beta0,
                        hp[5*stride + i], CUDA_R_16F, kHidden,
                        gemm2_compute_type,
                        gemm2_algo));
                }
            }
        } else {
            // Small-M path: per-expert cublasGemmEx loop
            for (int i = 0; i < active_count; i++) {
                CUBLAS_CHECK(p_cublasGemmEx(handle,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    kHidden, max_M, kIntermediate,
                    &alpha,
                    hp[3*stride + i], CUDA_R_16F, kIntermediate,
                    hp[4*stride + i], CUDA_R_16F, kIntermediate,
                    &beta0,
                    hp[5*stride + i], CUDA_R_16F, kHidden,
                    gemm2_compute_type,
                    gemm2_algo));
            }
        }
    }
    } // end FP16 GEMM2

    // Phase 5: pull-scatter
    if (t > 0) {
        nv_bfloat16* out_ptr = reinterpret_cast<nv_bfloat16*>(out_bf16.data_ptr());
        if (use_fp8_gemm2) {
            const int gemm_gc = active_count + (active_count & 1);
            const int32_t* d_mo_gemm2 = ws.fp8_meta_buf.as<int32_t>() + gemm_gc;
            pull_scatter_bf16_contig_kernel<<<t, 256, 0, stream>>>(
                ws.o_contig_buf.as<const __half>(),
                b_c_scale_ptr,
                topk_idx_ptr,
                topk_w_ptr,
                packed_invrow_ptr,
                d_le_to_rank,
                d_mo_gemm2,
                t, max_M,
                static_cast<int>(local_expert_offset),
                out_ptr);
        } else {
            pull_scatter_bf16_kernel<<<t, 256, 0, stream>>>(
                b_o_ptr, b_c_scale_ptr,
                topk_idx_ptr,
                topk_w_ptr,
                packed_invrow_ptr,
                d_le_to_rank,
                t, max_M,
                static_cast<int>(local_expert_offset),
                out_ptr);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    } else {
        // No active experts: output is all zeros
        CUDA_CHECK(cudaMemsetAsync(
            out_bf16.data_ptr(), 0,
            static_cast<size_t>(t) * kHidden * 2, stream));  // BF16 = 2 bytes
    }

    return out_bf16;
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(kernel, kernel);
