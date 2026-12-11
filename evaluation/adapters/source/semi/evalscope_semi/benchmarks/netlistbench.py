from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.dataset import Sample
from evalscope.api.metric import Score
from evalscope.api.registry import register_benchmark

from .case_adapter import CaseAdapter
from evalscope_semi.benchmarks.netlist_oracle import evaluate_case


REVISION = "413c56f4fedd2c574d4be0ffcc66480504f8d364"
SUBSETS = [
    "basic_compound_edit_sequence_12step", "basic_compound_edit_sequence_15step",
    "basic_compound_edit_sequence_3step", "basic_compound_edit_sequence_6step",
    "basic_compound_edit_sequence_9step", "connectivity_edit", "device_add",
    "device_remove", "device_replace", "parameter_edit", "rename_propagation",
    "subckt_inline_expand", "subckt_internal_compound_3step",
    "subckt_internal_compound_6step", "subckt_internal_compound_9step",
    "subckt_port_swap", "judgment", "T1", "T2a", "T2b", "T3", "T4", "T5", "T6",
]


@register_benchmark(BenchmarkMeta(
    name="netlistbench", pretty_name="NetlistBench v2",
    description="2,342 SPICE netlist recognition and manipulation cases with the official structural oracle.",
    dataset_id=str(Path(os.environ.get("SILICONCODER_BENCHMARK_DIR", "datasets")) / "netlistbench_v2_official"), subset_list=SUBSETS,
    default_subset="device_replace", prompt_template="{question}", system_prompt="",
    few_shot_num=0, metric_list=["acc"],
    tags=["Semiconductor", "SPICE", "Netlist", "Recognition", "Editing"],
))
class NetlistBenchAdapter(CaseAdapter):
    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        case_id = record.get("id")
        kind = str(record.get("kind", ""))
        if not isinstance(case_id, str) or not case_id.strip() or kind not in {"edit", "judgment", "recognition"}:
            raise ValueError("invalid frozen NetlistBench row")
        if not isinstance(record.get("input", {}).get("prompt"), str):
            raise ValueError("NetlistBench requires a frozen user prompt")
        identity = self.remember_case(record)
        return Sample(
            input=str(record["input"]["prompt"]), target="",
            subset_key=str(record["subset"]), metadata={**identity, "kind": kind},
        )

    def extract_answer(self, prediction: str, task_state: Any) -> str:
        del task_state
        return prediction.strip()

    _evaluate = staticmethod(evaluate_case)

    def match_score(self, original_prediction: str, filtered_prediction: str, reference: str, task_state: Any) -> Score:
        del reference
        score = Score(prediction=original_prediction, extracted_prediction=filtered_prediction, main_score_name="acc")
        record = self.lookup_case(task_state)
        passed, details = self._evaluate(record, filtered_prediction)
        score.value = {"acc": bool(passed)}
        score.explanation = f"Official NetlistBench v2 oracle: {'Passed' if passed else 'Failed'}"
        score.metadata = {"evaluator": "netlistbench-v2-official", "official_revision": REVISION, **details}
        return score
