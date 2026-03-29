import os
import sys
from pathlib import Path
from typing import Sequence

from flashinfer_bench import Benchmark, BenchmarkConfig, Solution, TraceSet

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.pack_solution import pack_solution  # noqa: E402


def _select_workloads(all_workloads: Sequence, *, definition_name: str):
    # Priority 1: explicit workload UUID list.
    workload_ids = os.getenv("FUSEMOE_WORKLOAD_IDS", "").strip()
    if workload_ids:
        requested = [x.strip() for x in workload_ids.split(",") if x.strip()]
        selected = []
        for req in requested:
            match = None
            for workload in all_workloads:
                wid = workload.workload.uuid
                if wid == req or wid.startswith(req):
                    match = workload
                    break
            if match is None:
                raise ValueError(
                    f"Unknown workload id/prefix '{req}' for definition '{definition_name}'"
                )
            selected.append(match)
        return selected

    # Priority 2: configurable index range (defaults preserve old behavior).
    start = int(os.getenv("FUSEMOE_WORKLOAD_START", "8"))
    count = int(os.getenv("FUSEMOE_WORKLOAD_COUNT", "2"))
    end = start + count
    if start < 0 or count <= 0 or end > len(all_workloads):
        raise ValueError(
            f"Invalid workload slice [{start}:{end}] for {len(all_workloads)} workloads"
        )
    return list(all_workloads[start:end])


def main() -> None:
    solution_path = pack_solution()
    solution = Solution.model_validate_json(solution_path.read_text())

    trace_set = TraceSet.from_path(os.environ["FIB_DATASET_PATH"])
    definition = trace_set.definitions[solution.definition]
    all_workloads = trace_set.workloads[solution.definition]
    workloads = _select_workloads(all_workloads, definition_name=solution.definition)

    bench_trace_set = TraceSet(
        root=trace_set.root,
        definitions={definition.name: definition},
        solutions={definition.name: [solution]},
        workloads={definition.name: workloads},
        traces={definition.name: []},
    )

    config = BenchmarkConfig(warmup_runs=1, iterations=5, num_trials=1, timeout_seconds=600)
    benchmark = Benchmark(bench_trace_set, config)
    result = benchmark.run_all(dump_traces=True)

    traces = result.traces.get(definition.name, [])
    print("traces", len(traces))
    print("selected_workloads")
    for idx, workload in enumerate(workloads):
        axes = getattr(workload.workload, "axes", {})
        print(idx, workload.workload.uuid, axes)
    for trace in traces:
        print(trace.workload.uuid, trace.evaluation.status)
        if trace.evaluation.performance:
            print("latency_ms", trace.evaluation.performance.latency_ms)
            print("ref_latency_ms", trace.evaluation.performance.reference_latency_ms)
            print("speedup", trace.evaluation.performance.speedup_factor)
        if trace.evaluation.correctness:
            print("max_abs_error", trace.evaluation.correctness.max_absolute_error)
            print("max_rel_error", trace.evaluation.correctness.max_relative_error)


if __name__ == "__main__":
    main()
