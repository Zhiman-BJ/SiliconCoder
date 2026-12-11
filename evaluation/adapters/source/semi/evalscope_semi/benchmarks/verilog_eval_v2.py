from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.dataset import Sample
from evalscope.api.messages import ChatMessageUser
from evalscope.api.metric import Score
from evalscope.api.mixin.code_execution_sandbox_mixin import CodeExecutionSandboxMixin
from evalscope.api.registry import register_benchmark

from .case_adapter import CaseAdapter
from evalscope_semi.benchmarks.frozen_hdl import evaluate_in_sandbox, validate_case
from evalscope_semi.benchmarks.verilog_eval_v2_official import (
    OFFICIAL_REVISION,
    extract_verilog,
    official_prompt,
    prepare_official_candidate,
)


BENCHMARK_NAME = "verilog_eval_v2"
DATASET_ID = str(Path(os.environ.get("SILICONCODER_BENCHMARK_DIR", "datasets")) / "verilog_eval_v2_official")


@register_benchmark(
    BenchmarkMeta(
        name=BENCHMARK_NAME,
        pretty_name="VerilogEval v2",
        description=(
            "The 156 official HumanEval designs in both specification-to-RTL and "
            "code-completion formats, scored with the frozen Icarus v12 harness."
        ),
        dataset_id=DATASET_ID,
        subset_list=["spec-to-rtl", "code-complete-iccad2023"],
        default_subset="spec-to-rtl",
        prompt_template="{question}",
        system_prompt="",
        few_shot_num=0,
        metric_list=["acc", "pass@1"],
        primary_metric="pass@1",
        tags=["Semiconductor", "Coding", "Verilog", "VerilogEval", "Sandbox"],
    )
)
class VerilogEvalV2Adapter(CodeExecutionSandboxMixin, CaseAdapter):
    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        validate_case(record)
        identity = self.remember_case(record)
        return Sample(
            input=[ChatMessageUser(content=official_prompt(record))],
            target="",
            subset_key=str(record["subset"]),
            metadata={**identity, "task": record["subset"]},
        )

    def extract_answer(self, prediction: str, task_state: Any) -> str:
        return extract_verilog(prediction)

    def match_score(
        self,
        original_prediction: str,
        filtered_prediction: str,
        reference: str,
        task_state: Any,
    ) -> Score:
        del reference
        score = Score(
            prediction=original_prediction,
            extracted_prediction=filtered_prediction,
            main_score_name="pass@1",
        )
        case = self.lookup_case(task_state)
        prepared_case, prepared_prediction = prepare_official_candidate(
            case, filtered_prediction
        )
        passed, details = evaluate_in_sandbox(
            self, prepared_prediction, prepared_case
        )
        score.value = {"acc": bool(passed), "pass@1": bool(passed)}
        score.explanation = f"Official VerilogEval v2 harness: {'Passed' if passed else 'Failed'}"
        score.metadata = {
            "execution_method": "remote_sandbox",
            "evaluator": "verilog-eval-v2-iverilog-v12",
            "official_revision": OFFICIAL_REVISION,
            **details,
        }
        return score
