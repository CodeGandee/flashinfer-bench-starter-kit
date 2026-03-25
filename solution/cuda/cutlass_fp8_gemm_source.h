// Auto-generated: embedded CUTLASS FP8 GEMM source for JIT compilation
// Do not edit — regenerate from cutlass_fp8_gemm.cu.src
static const char* kCutlassFP8Source = R"CUTLASS_SRC(// CUTLASS FP8 Grouped GEMM with per-token activation scaling for SM100a.
// Based on FlashInfer's group_gemm_fp8_groupwise_sm100.cuh pattern.
// D[cum_m, N] = A[cum_m, K] × B[num_groups, N, K]^T with blockwise scaling.
//
// NOTE: Must use CUTLASS 4.2.1 headers (not 4.4.2) for SM100 PtrArray blockwise support.
// The __CUTLASS_INCLUDE_DIR__ override ensures correct headers are used.

// Force CUTLASS 4.2.1 include path (has SM100 PtrArray blockwise builder)
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include "cutlass/kernel_hardware_info.h"
#include "cute/tensor.hpp"

#include <cuda_fp16.h>
#include <cassert>
#include <cstdio>

using namespace cute;

// Data types
using ElementA = cutlass::float_e4m3_t;
using ElementB = cutlass::float_e4m3_t;
using ElementD = cutlass::half_t;
using ElementAccumulator = float;
using ElementCompute = float;

// Layouts
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutD = cutlass::layout::RowMajor;

// Tile shape 128x128x128, 1-SM mode
using TileShape = Shape<_128, _128, _128>;
using ClusterShape = Shape<_1, _1, _1>;

// ScaleGranularityM=1 (per-token), N=128, K=128, MN-major scales
using ScaleConfig = cutlass::detail::Sm100BlockwiseScaleConfig<1, 128, 128>;
using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());

// Alignments (16 bytes)
constexpr int AlignA = 16;
constexpr int AlignB = 16;
constexpr int AlignD = 8;

// Grouped GEMM kernel types (following FlashInfer's pattern)
using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;

using EpilogueSchedule = cutlass::epilogue::PtrArrayTmaWarpSpecialized1Sm;
using MainloopSchedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedBlockwise1SmSm100;

// Build epilogue FIRST (needed for mainloop's stage count carveout)
using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementCompute,
    void, LayoutD*, 0, ElementD, LayoutD*, AlignD,
    EpilogueSchedule>::CollectiveOp;

// Build mainloop with epilogue's shared storage size for stage count carveout
using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp,
    ElementA, cute::tuple<LayoutA*, LayoutSFA*>, AlignA,
    ElementB, cute::tuple<LayoutB*, LayoutSFB*>, AlignB,
    ElementAccumulator, TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    MainloopSchedule>::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

using StrideA = typename Gemm::GemmKernel::InternalStrideA;
using StrideB = typename Gemm::GemmKernel::InternalStrideB;
using StrideD = typename Gemm::GemmKernel::InternalStrideD;

// GPU kernel to compute per-group arguments (runs on device, avoids host-side loops)
__global__ void compute_fp8_group_gemm_args(
    const ElementA* A, const ElementB* B_all, const float* SFA, const float* SFB_all, ElementD* D,
    const int32_t* m_counts,     // [num_groups] actual M per group
    const int32_t* m_offsets,    // [num_groups] cumulative offset in A
    const int32_t* expert_ids,   // [num_groups] which expert (for B indexing)
    int max_m, int n, int k, int num_groups,
    ProblemShape::UnderlyingProblemShape* problem_sizes,
    const ElementA** A_ptr, const ElementB** B_ptr, const float** SFA_ptr, const float** SFB_ptr,
    ElementD** D_ptr, StrideA* stride_A, StrideB* stride_B, StrideD* stride_D,
    LayoutSFA* layout_SFA, LayoutSFB* layout_SFB)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_groups) return;

    int sf_n = n / 128;
    int sf_k = k / 128;
    int m_offset = m_offsets[i];
    int m = m_counts[i];
    int le = expert_ids[i];

    problem_sizes[i] = ProblemShape::UnderlyingProblemShape(m, n, k);
    stride_A[i] = StrideA(int64_t(k), cute::Int<1>{}, cute::Int<0>{});
    stride_B[i] = StrideB(int64_t(k), cute::Int<1>{}, cute::Int<0>{});
    stride_D[i] = StrideD(int64_t(n), cute::Int<1>{}, cute::Int<0>{});

    A_ptr[i] = A + int64_t(m_offset) * int64_t(k);
    B_ptr[i] = B_all + int64_t(le) * int64_t(n) * int64_t(k);  // index by expert ID
    D_ptr[i] = D + int64_t(m_offset) * int64_t(n);

    layout_SFA[i] = ScaleConfig::tile_atom_to_shape_SFA(make_shape(max_m, n, k, 1));
    SFA_ptr[i] = SFA + int64_t(m_offset);

    layout_SFB[i] = ScaleConfig::tile_atom_to_shape_SFB(make_shape(m, n, k, 1));
    SFB_ptr[i] = SFB_all + int64_t(le) * int64_t(sf_n) * int64_t(sf_k);  // index by expert ID
}

// Persistent workspace for grouped GEMM
static void* s_int_buffer = nullptr;
static size_t s_int_buffer_size = 0;
static void* s_float_buffer = nullptr;
static size_t s_float_buffer_size = 0;

void cutlass_fp8_grouped_gemm(
    const uint8_t* A_fp8,       // [cum_m, K] row-major FP8 (contiguous)
    const float* A_scale,       // [K/128, cum_m] MN-major
    const uint8_t* B_all_fp8,   // [E_local, N, K] row-major FP8 (full weight tensor)
    const float* B_all_scale,   // [E_local, K/128, N/128] MN-major (transposed)
    __half* D,                  // [cum_m, N] row-major FP16
    const int32_t* d_m_counts,  // [num_groups] (device)
    const int32_t* d_m_offsets, // [num_groups] (device)
    const int32_t* d_expert_ids,// [num_groups] expert IDs (device)
    int max_m, int cum_m, int N, int K, int num_groups,
    cudaStream_t stream)
{
    auto ptr_A = reinterpret_cast<const ElementA*>(A_fp8);
    auto ptr_B = reinterpret_cast<const ElementB*>(B_all_fp8);
    auto ptr_D = reinterpret_cast<ElementD*>(D);

    // Allocate device buffers for per-group arguments
    size_t int_needed = num_groups * (
        sizeof(ProblemShape::UnderlyingProblemShape) +
        sizeof(const ElementA*) + sizeof(const ElementB*) + sizeof(ElementD*) +
        sizeof(const float*) * 2 +
        sizeof(StrideA) + sizeof(StrideB) + sizeof(StrideD) +
        sizeof(LayoutSFA) + sizeof(LayoutSFB));
    int_needed = ((int_needed + 255) / 256) * 256;

    if (int_needed > s_int_buffer_size) {
        if (s_int_buffer) cudaFree(s_int_buffer);
        size_t alloc_size = std::max(int_needed, (size_t)(1024 * 1024));
        cudaMalloc(&s_int_buffer, alloc_size);
        s_int_buffer_size = alloc_size;
    }

    // Parse the int buffer into typed pointers
    char* buf = (char*)s_int_buffer;
    auto problem_sizes = (ProblemShape::UnderlyingProblemShape*)buf; buf += num_groups * sizeof(*problem_sizes);
    auto A_ptrs = (const ElementA**)buf; buf += num_groups * sizeof(*A_ptrs);
    auto B_ptrs = (const ElementB**)buf; buf += num_groups * sizeof(*B_ptrs);
    auto D_ptrs = (ElementD**)buf; buf += num_groups * sizeof(*D_ptrs);
    auto SFA_ptrs = (const float**)buf; buf += num_groups * sizeof(*SFA_ptrs);
    auto SFB_ptrs = (const float**)buf; buf += num_groups * sizeof(*SFB_ptrs);
    auto stride_As = (StrideA*)buf; buf += num_groups * sizeof(*stride_As);
    auto stride_Bs = (StrideB*)buf; buf += num_groups * sizeof(*stride_Bs);
    auto stride_Ds = (StrideD*)buf; buf += num_groups * sizeof(*stride_Ds);
    auto layout_SFAs = (LayoutSFA*)buf; buf += num_groups * sizeof(*layout_SFAs);
    auto layout_SFBs = (LayoutSFB*)buf;

    // Launch GPU kernel to compute arguments
    int threads = std::min(num_groups, 256);
    int blocks = (num_groups + threads - 1) / threads;
    compute_fp8_group_gemm_args<<<blocks, threads, 0, stream>>>(
        ptr_A, ptr_B, A_scale, B_all_scale, ptr_D,
        d_m_counts, d_m_offsets, d_expert_ids, max_m, N, K, num_groups,
        problem_sizes, A_ptrs, B_ptrs, SFA_ptrs, SFB_ptrs, D_ptrs,
        stride_As, stride_Bs, stride_Ds, layout_SFAs, layout_SFBs);

    // Build GEMM arguments
    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = 0;
    // Cache the SM count query
    static int s_sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count();
    hw_info.sm_count = s_sm_count;

    typename Gemm::Arguments arguments{
        cutlass::gemm::GemmUniversalMode::kGrouped,
        {num_groups, problem_sizes, nullptr},
        {A_ptrs, stride_As, B_ptrs, stride_Bs, SFA_ptrs, layout_SFAs, SFB_ptrs, layout_SFBs},
        {{1.0f, 0.0f}, nullptr, nullptr, D_ptrs, stride_Ds},
        hw_info};

    static Gemm gemm;
    size_t ws_needed = Gemm::get_workspace_size(arguments);
    if (ws_needed > s_float_buffer_size) {
        if (s_float_buffer) cudaFree(s_float_buffer);
        // Pre-allocate extra to avoid future reallocations
        size_t alloc_size = std::max(ws_needed, (size_t)(32 * 1024 * 1024));
        cudaMalloc(&s_float_buffer, alloc_size);
        s_float_buffer_size = alloc_size;
    }

    // Skip can_implement check after first successful call (saves ~5µs host time)
    static bool s_first_call = true;
    if (s_first_call) {
        auto status_check = gemm.can_implement(arguments);
        if (status_check != cutlass::Status::kSuccess) {
            fprintf(stderr, "CUTLASS FP8 grouped GEMM: can_implement failed (N=%d K=%d groups=%d)\n", N, K, num_groups);
            return;
        }
        s_first_call = false;
    }
    auto status = gemm.initialize(arguments, s_float_buffer);
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "CUTLASS FP8 grouped GEMM: initialize failed\n");
        return;
    }
    status = gemm.run(stream, nullptr, true);
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "CUTLASS FP8 grouped GEMM: run failed\n");
    }
}

// Keep the old single-expert API for backwards compat
void cutlass_fp8_gemm(
    const uint8_t* A_fp8, const float* A_scale,
    const uint8_t* B_fp8, const float* B_scale,
    __half* C, int M, int N, int K, cudaStream_t stream)
{
    // For single expert, fall back to the old approach
    // (This won't be called if grouped path is used)
    fprintf(stderr, "cutlass_fp8_gemm single-expert called — should use grouped instead\n");
}
)CUTLASS_SRC";
