from __future__ import annotations

import os
from pathlib import Path

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.registry import register_benchmark

from evalscope_semi.benchmarks.frozen_adapter import FrozenSandboxAdapter


@register_benchmark(
    BenchmarkMeta(
        name="creativeval_functionality",
        pretty_name="CreativEval Functionality",
        description=(
            "The official 111 single-module and 9 elaboration prompts, scored "
            "for functional correctness before multi-sample creativity aggregation."
        ),
        dataset_id=str(Path(os.environ.get("SILICONCODER_BENCHMARK_DIR", "datasets")) / "creativeval_functionality"),
        subset_list=["fluency-originality-base", "elaboration"],
        default_subset="fluency-originality-base",
        prompt_template="{question}",
        system_prompt=(
            "Complete the requested Verilog top_module. Return complete Verilog "
            "source, including any helper modules the prompt requires."
        ),
        few_shot_num=0,
        metric_list=["acc", "pass@1"],
        primary_metric="pass@1",
        tags=["Semiconductor", "Coding", "Verilog", "CreativEval", "Sandbox"],
    )
)
class CreativEvalFunctionalityAdapter(FrozenSandboxAdapter):
    EVALUATOR = "creativeval-official-functionality-iverilog"
    OFFICIAL_REVISION = "435e0f687581583576f600119a9f8a3a4acea03b"
    EXTRACT_MODE = "verilog"
    TIMEOUT = 90
