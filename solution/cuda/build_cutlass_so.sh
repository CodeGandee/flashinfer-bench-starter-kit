#!/bin/bash
# Build libcutlass_bw_gemm.so for FuseMoE CUDA kernel
# Usage: bash scripts/build_cutlass_so.sh [output_path]

set -e

SO_PATH="${1:-/tmp/libcutlass_bw_gemm.so}"
SRC_PATH="/tmp/cutlass_bw_build.cu"
STUBS_DIR="/tmp/trtllm_stubs"

echo "=== Building CUTLASS blockwise FP8 GEMM library ==="

# Step 1: Find CUTLASS include path
CUTLASS_INC=$(python3 -c "
import os, glob

# Try multiple search strategies
candidates = []

# 1. From flashinfer
try:
    import flashinfer
    d = os.path.join(os.path.dirname(flashinfer.__file__), 'data')
    if os.path.isdir(d):
        for x in os.listdir(d):
            p = os.path.join(d, x)
            if 'cutlass' in x and os.path.isdir(p):
                # Check if it has cutlass headers directly or in include/
                if os.path.exists(os.path.join(p, 'cutlass')):
                    candidates.append(p)
                elif os.path.exists(os.path.join(p, 'include', 'cutlass')):
                    candidates.append(os.path.join(p, 'include'))
except ImportError:
    pass

# 2. Common system paths
for p in [
    '/usr/local/cutlass/include',
    '/opt/cutlass/include',
]:
    if os.path.exists(os.path.join(p, 'cutlass')):
        candidates.append(p)

# 3. pip installed cutlass
try:
    import cutlass
    p = os.path.join(os.path.dirname(cutlass.__file__), 'include')
    if os.path.exists(os.path.join(p, 'cutlass')):
        candidates.append(p)
except ImportError:
    pass

# Prefer paths with 'include' in name, then newer versions
candidates.sort(key=lambda x: ('include' in x, '44' in x), reverse=True)
print(candidates[0] if candidates else '')
" 2>/dev/null)

if [ -z "$CUTLASS_INC" ] || [ ! -d "$CUTLASS_INC" ]; then
    echo "ERROR: Cannot find CUTLASS include directory"
    echo "Searched: flashinfer/data/cutlass*, /usr/local/cutlass, pip cutlass"
    echo "Fix: set CUTLASS_INC manually and re-run, or pip install nvidia-cutlass"
    exit 1
fi
echo "CUTLASS include: $CUTLASS_INC"

# Check for tools/util/include (some CUTLASS installs split headers)
CUTLASS_EXTRA_INC=""
CUTLASS_PARENT=$(dirname "$CUTLASS_INC")
if [ -d "$CUTLASS_PARENT/tools/util/include/cutlass" ]; then
    CUTLASS_EXTRA_INC="$CUTLASS_PARENT/tools/util/include"
    echo "CUTLASS extra include: $CUTLASS_EXTRA_INC"
elif [ -d "$CUTLASS_INC/../tools/util/include/cutlass" ]; then
    CUTLASS_EXTRA_INC=$(realpath "$CUTLASS_INC/../tools/util/include")
    echo "CUTLASS extra include: $CUTLASS_EXTRA_INC"
fi

# Step 2: Detect GPU architecture
SM_ARCH=$(python3 -c "
import torch
if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability()
    print(f'sm_{cap[0]*10+cap[1]}a')
else:
    print('sm_100a')
" 2>/dev/null)
echo "Target arch: $SM_ARCH"

# Step 3: Create TRT-LLM stub headers
mkdir -p "$STUBS_DIR/tensorrt_llm/common"
cat > "$STUBS_DIR/tensorrt_llm/common/assert.h" << 'STUB_EOF'
#pragma once
#define TLLM_CHECK(x)
#define TLLM_CHECK_WITH_INFO(x,...)
STUB_EOF
echo "Stubs created: $STUBS_DIR"

# Step 4: Write CUTLASS source if not exists
if [ ! -f "$SRC_PATH" ]; then
cat > "$SRC_PATH" << 'SRC_EOF'
// CUTLASS blockwise FP8 GEMM with expert_ids mapping (no D2D weight copy)
#include <cuda_runtime.h>
#include <algorithm>
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include "cutlass/util/packed_stride.hpp"
using namespace cute;
using EA = cutlass::float_e4m3_t; using EB = cutlass::float_e4m3_t;
using EAcc = float; using EC = cutlass::bfloat16_t;
using LA = cutlass::layout::RowMajor; using LB = cutlass::layout::ColumnMajor;
using LC = cutlass::layout::RowMajor;
using Tl = Shape<_128,_128,_128>; using Cl = Shape<_1,_1,_1>;
using SC = cutlass::detail::Sm100BlockwiseScaleConfig<1,128,128,UMMA::Major::K,UMMA::Major::K>;
using LSFA = decltype(SC::deduce_layoutSFA()); using LSFB = decltype(SC::deduce_layoutSFB());
using PS = cutlass::gemm::GroupProblemShape<Shape<int,int,int>>;
using Ep = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm100,cutlass::arch::OpClassTensorOp,Tl,Cl,
    cutlass::epilogue::collective::EpilogueTileAuto,
    EAcc,EAcc,EC,LC*,8,EC,LC*,8,
    cutlass::epilogue::PtrArrayTmaWarpSpecialized1Sm>::CollectiveOp;
using Ml = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm100,cutlass::arch::OpClassTensorOp,
    EA,cute::tuple<LA*,LSFA*>,16,EB,cute::tuple<LB*,LSFB*>,16,
    EAcc,Tl,Cl,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename Ep::SharedStorage))>,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedBlockwise1SmSm100>::CollectiveOp;
using Kn = cutlass::gemm::kernel::GemmUniversal<PS,Ml,Ep>;
using Gm = cutlass::gemm::device::GemmUniversalAdapter<Kn>;
using StA = typename Gm::GemmKernel::InternalStrideA;
using StB = typename Gm::GemmKernel::InternalStrideB;
using StD = typename Gm::GemmKernel::InternalStrideD;
using ILSFA = cute::remove_pointer_t<typename Ml::LayoutSFA>;
using ILSFB = cute::remove_pointer_t<typename Ml::LayoutSFB>;

__global__ void prep(EA* A, EB* B, EAcc* SFA, EAcc* SFB, EC* D,
    int* mi, int* expert_ids, int n, int k, int ng,
    PS::UnderlyingProblemShape* ps, const EA** pA, const EB** pB,
    const EAcc** pSFA, const EAcc** pSFB, EC** pD,
    StA* sA, StB* sB, StD* sD, ILSFA* lA, ILSFB* lB) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=ng) return;
#if (__CUDACC_VER_MAJOR__>=12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__>=900))
    asm volatile("griddepcontrol.wait;");
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    int sk=k/128, sn=n/128, off=mi[i], m=mi[i+1]-off;
    int eid = expert_ids[i];
    ps[i]=PS::UnderlyingProblemShape(m,n,k);
    sA[i]=cutlass::make_cute_packed_stride(StA{},{m,k,1});
    sB[i]=cutlass::make_cute_packed_stride(StB{},{n,k,1});
    sD[i]=cutlass::make_cute_packed_stride(StD{},{m,n,1});
    pA[i]=A+int64_t(off)*k;
    pB[i]=B+int64_t(eid)*n*k;
    pD[i]=D+int64_t(off)*n;
    lA[i]=SC::tile_atom_to_shape_SFA(make_shape(m,n,k,1));
    pSFA[i]=SFA+int64_t(off)*sk;
    lB[i]=SC::tile_atom_to_shape_SFB(make_shape(m,n,k,1));
    pSFB[i]=SFB+int64_t(eid)*sn*sk;
}

static Gm g_gemm;
static cutlass::KernelHardwareInfo g_hw;
static void* g_ws=nullptr; static size_t g_ws_sz=0;
static bool g_init=false;
static int g_mx=0;
static PS::UnderlyingProblemShape* d_ps=nullptr;
static EA const** d_pA=nullptr; static EB const** d_pB=nullptr; static EC** d_pD=nullptr;
static EAcc const** d_pSFA=nullptr; static EAcc const** d_pSFB=nullptr;
static StA* d_sA=nullptr; static StB* d_sB=nullptr; static StD* d_sD=nullptr;
static ILSFA* d_lA=nullptr; static ILSFB* d_lB=nullptr;

static void grow(int G){if(G<=g_mx)return;int n=std::max(G,64);
    if(d_ps){cudaFree(d_ps);cudaFree(d_pA);cudaFree(d_pB);cudaFree(d_pD);
             cudaFree(d_pSFA);cudaFree(d_pSFB);cudaFree(d_sA);cudaFree(d_sB);
             cudaFree(d_sD);cudaFree(d_lA);cudaFree(d_lB);}
    cudaMalloc(&d_ps,n*sizeof(*d_ps));cudaMalloc(&d_pA,n*sizeof(*d_pA));
    cudaMalloc(&d_pB,n*sizeof(*d_pB));cudaMalloc(&d_pD,n*sizeof(*d_pD));
    cudaMalloc(&d_pSFA,n*sizeof(*d_pSFA));cudaMalloc(&d_pSFB,n*sizeof(*d_pSFB));
    cudaMalloc(&d_sA,n*sizeof(*d_sA));cudaMalloc(&d_sB,n*sizeof(*d_sB));
    cudaMalloc(&d_sD,n*sizeof(*d_sD));
    cudaMalloc(&d_lA,n*sizeof(*d_lA));cudaMalloc(&d_lB,n*sizeof(*d_lB));g_mx=n;}

struct GemmArgs {
    int num_groups; int N, K;
    void* A; void* B; void* D; void* SFA; void* SFB;
    int* m_indptr; int* expert_ids;
};

extern "C" int cutlass_blockwise_fp8_gemm(GemmArgs* a, cudaStream_t stream) {
    if(!g_init){g_hw.device_id=0;g_hw.sm_count=cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);g_init=true;}
    int G=a->num_groups; grow(G);
    {cudaLaunchConfig_t c; c.gridDim=(G+255)/256; c.blockDim=std::min(G,256);
     c.dynamicSmemBytes=0; c.stream=stream;
     cudaLaunchAttribute at[1]; at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
     at[0].val.programmaticStreamSerializationAllowed=true; c.numAttrs=1; c.attrs=at;
     cudaLaunchKernelEx(&c,prep,(EA*)a->A,(EB*)a->B,(EAcc*)a->SFA,(EAcc*)a->SFB,(EC*)a->D,
        a->m_indptr,a->expert_ids,a->N,a->K,G,
        d_ps,(const EA**)d_pA,(const EB**)d_pB,(const EAcc**)d_pSFA,(const EAcc**)d_pSFB,
        (EC**)d_pD,d_sA,d_sB,d_sD,d_lA,d_lB);}
    typename Gm::Arguments args{cutlass::gemm::GemmUniversalMode::kGrouped,
        {G,d_ps,nullptr},{(const EA**)d_pA,d_sA,(const EB**)d_pB,d_sB,
         (const EAcc**)d_pSFA,d_lA,(const EAcc**)d_pSFB,d_lB},
        {{},nullptr,nullptr,(EC**)d_pD,d_sD},g_hw};
    args.epilogue.thread.alpha=1.f; args.epilogue.thread.beta=0.f;
    auto st=g_gemm.can_implement(args); if(st!=cutlass::Status::kSuccess) return -1;
    size_t need=Gm::get_workspace_size(args);
    if(need>g_ws_sz){if(g_ws)cudaFree(g_ws);cudaMalloc(&g_ws,need);g_ws_sz=need;}
    st=g_gemm.initialize(args,g_ws,stream); if(st!=cutlass::Status::kSuccess) return -2;
    st=g_gemm.run(stream); return st==cutlass::Status::kSuccess?0:-3;
}
SRC_EOF
echo "Source written: $SRC_PATH"
fi

# Step 5: Compile
echo "Compiling..."
EXTRA_INC_FLAG=""
if [ -n "$CUTLASS_EXTRA_INC" ]; then
    EXTRA_INC_FLAG="-I$CUTLASS_EXTRA_INC"
fi

nvcc -O2 -std=c++17 -arch="$SM_ARCH" --shared -Xcompiler -fPIC \
    --expt-relaxed-constexpr -DNDEBUG \
    -I"$CUTLASS_INC" $EXTRA_INC_FLAG -I"$STUBS_DIR" \
    "$SRC_PATH" -o "$SO_PATH" -lcudart

echo "=== Build successful ==="
echo "Output: $SO_PATH"

# Step 6: Verify
python3 -c "import ctypes; ctypes.CDLL('$SO_PATH'); print('Verification: OK')"
