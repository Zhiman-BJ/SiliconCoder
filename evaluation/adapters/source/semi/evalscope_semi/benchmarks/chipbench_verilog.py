from __future__ import annotations

import os
from pathlib import Path

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.registry import register_benchmark

from evalscope_semi.benchmarks.frozen_adapter import FrozenSandboxAdapter


BENCHMARK_NAME = "chipbench_verilog"
DATASET_ID = str(Path(os.environ.get("SILICONCODER_BENCHMARK_DIR", "datasets")) / "chipbench_verilog")
OFFICIAL_REVISION = "b4ba3a06759804ec88c26c3cf15b28b9a90b3443"


@register_benchmark(
    BenchmarkMeta(
        name=BENCHMARK_NAME,
        pretty_name="ChipBench Verilog",
        description=(
            "The paper-defined 44 generation cases and 89 zero-shot debugging "
            "cases, scored with frozen official Icarus testbenches."
        ),
        dataset_id=DATASET_ID,
        subset_list=["generation", "debug-zero-shot"],
        default_subset="generation",
        prompt_template="{question}",
        system_prompt=(
            "You are an expert RTL designer. Return only the complete corrected "
            "or generated synthesizable Verilog implementation requested by the task."
        ),
        few_shot_num=0,
        metric_list=["acc", "pass@1"],
        primary_metric="pass@1",
        tags=["Semiconductor", "Coding", "Verilog", "ChipBench", "Sandbox"],
    )
)
class ChipBenchVerilogAdapter(FrozenSandboxAdapter):
    EVALUATOR = "chipbench-official-iverilog-v12"
    OFFICIAL_REVISION = OFFICIAL_REVISION
    EXTRACT_MODE = "verilog"
    TIMEOUT = 90
