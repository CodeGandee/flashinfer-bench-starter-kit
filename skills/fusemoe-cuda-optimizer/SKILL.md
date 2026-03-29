---
name: fusemoe-cuda-optimizer
description: Practical workflow for optimizing FlashInfer FuseMoE CUDA kernels with run_one_moe/run_local and NCU on B200 (SM100).
---

# FuseMoE CUDA Optimization Skill (flashinfer-bench-starter-kit)

Use this skill when optimizing `solution/cuda/kernel.cu`.

## 1) Environment Setup

Always pin to GPU 4,5:

```bash
export CUDA_VISIBLE_DEVICES=4,5
export FIB_DATASET_PATH=/home/hanling/code_agent/dataset/mlsys26-contest
```

Run from repo root: `/home/hanling/code_agent/flashinfer-bench-starter-kit`.

## 2) Fast Iteration with `run_one_moe.py`

### Default quick check
```bash
python scripts/run_one_moe.py
```

### Select workloads by UUID/prefix
```bash
CUDA_VISIBLE_DEVICES=4,5 \
FUSEMOE_WORKLOAD_IDS=58a34f27,5e8dc11c \
python scripts/run_one_moe.py
```

### Select workloads by index range
```bash
CUDA_VISIBLE_DEVICES=4,5 \
FUSEMOE_WORKLOAD_START=0 \
FUSEMOE_WORKLOAD_COUNT=11 \
python scripts/run_one_moe.py
```

Notes:
- `FUSEMOE_WORKLOAD_IDS` has highest priority.
- Use short-seq IDs and low-speedup IDs explicitly, not only long-seq defaults.
- Validate `EvaluationStatus.PASSED` before performance conclusions.

## 3) Full Evaluation with `run_local.py`

```bash
CUDA_VISIBLE_DEVICES=4,5 python scripts/run_local.py
```

Use this for final gating after `run_one_moe.py` passes.

## 4) NCU Profiling Workflow (Practical)

## 4.1 Avoid over-capture
Do not start with unbounded full capture. It can run for a very long time.

Recommended bounded template:
```bash
CUDA_VISIBLE_DEVICES=4,5 \
FUSEMOE_WORKLOAD_IDS=58a34f27,5e8dc11c \
ncu --target-processes all \
    --set full \
    --launch-skip 80 \
    --launch-count 220 \
    --kernel-name-base demangled \
    --kernel-name "regex:cutlass3x_sm100_tensorop.*tma.*|dequant_w13_batched_kernel|dequant_w2_batched_kernel|gather_dequant_hidden_kernel|swiglu_kernel|weighted_scatter_add_kernel" \
    -o ncu_fusemoe_focus \
    python scripts/run_one_moe.py
```

Why:
- `--target-processes all` is required (benchmark uses subprocesses).
- `--launch-skip`/`--launch-count` keeps runtime manageable.
- `--kernel-name` regex isolates the kernels you care about.

## 4.2 Inspect report quickly
```bash
ncu --import ncu_fusemoe_focus.ncu-rep \
    --page details \
    --print-summary per-kernel \
    --print-units base
```

Useful grep:
```bash
ncu --import ncu_fusemoe_focus.ncu-rep --page details --print-summary per-kernel --print-units base \
  | rg "tensorop|tma|gather_dequant_hidden_kernel|dequant_w13_batched_kernel|dequant_w2_batched_kernel|swiglu_kernel|weighted_scatter_add_kernel"
```

## 4.3 Verify TMA + warp-specialized path
Look for kernel names like:
- `cutlass3x_sm100_tensorop_*_epi_tma_*`

If these appear in your run, TMA/TensorOp dispatch is active.

## 4.4 Common NCU pitfall
- `--set speedOfLight` can show warning `No metrics to collect found in sections` in some setups.
- If that happens, switch to `--set full` with bounded launches.

## 5) A/B Performance Gating

Compare feature toggles with identical workload sets.

Example (cuBLASLt path on/off):
```bash
CUDA_VISIBLE_DEVICES=4,5 FUSEMOE_USE_CUBLASLT=1 FUSEMOE_WORKLOAD_START=0 FUSEMOE_WORKLOAD_COUNT=11 python scripts/run_one_moe.py | tee /tmp/on.log
CUDA_VISIBLE_DEVICES=4,5 FUSEMOE_USE_CUBLASLT=0 FUSEMOE_WORKLOAD_START=0 FUSEMOE_WORKLOAD_COUNT=11 python scripts/run_one_moe.py | tee /tmp/off.log
```

Compute mean speedup quickly:
```bash
awk '/speedup /{sum+=$2;cnt+=1} END{printf("mean_speedup %.6f (%d workloads)\n", sum/cnt, cnt)}' /tmp/on.log
awk '/speedup /{sum+=$2;cnt+=1} END{printf("mean_speedup %.6f (%d workloads)\n", sum/cnt, cnt)}' /tmp/off.log
```

Because performance is noisy, run multiple times for final claims.

## 6) Current CUDA Tuning Knobs (Kernel Side)

Frequently used env knobs:
- `FUSEMOE_USE_CUBLASLT` (`1/0`)
- `FUSEMOE_LT_LONGSEQ_ONLY` (`1/0`)
- `FUSEMOE_LT_MIN_N` (default tuned to `128`)
- `FUSEMOE_LT_WORKSPACE_MB` (default `64`)
- `FUSEMOE_GEMM_N_ALIGN`, `FUSEMOE_SHORT_GEMM_N_ALIGN`
- `FUSEMOE_BF16_VEC_MIN_ELEMENTS`
- `FUSEMOE_WORKLOAD_IDS`, `FUSEMOE_WORKLOAD_START`, `FUSEMOE_WORKLOAD_COUNT`

## 7) Decision Rule

Keep an optimization only when all are true:
1. correctness passes (`EvaluationStatus.PASSED`)
2. targeted bottleneck improves in NCU
3. mean speedup improves on selected `run_one_moe.py` set
4. `run_local.py` does not regress overall
