from __future__ import annotations

from typing import Any

from evalscope.api.dataset import Sample
from evalscope.api.metric import Score
from evalscope.api.mixin.code_execution_sandbox_mixin import CodeExecutionSandboxMixin

from .case_adapter import CaseAdapter
from evalscope_semi.benchmarks.code_extraction import extract_code
from evalscope_semi.benchmarks.frozen_hdl import evaluate_in_sandbox, validate_case


class FrozenSandboxAdapter(CodeExecutionSandboxMixin, CaseAdapter):
    EVALUATOR = "frozen-official-harness"
    OFFICIAL_REVISION = ""
    EXTRACT_MODE = "code"
    TIMEOUT = 240

    def record_to_sample(self, record: dict[str, Any]) -> Sample:
        validate_case(record)
        identity = self.remember_case(record)
        prompt = str(record["input"]["prompt"])
        system_prompt = record["input"].get("system_prompt")
        if isinstance(system_prompt, str) and system_prompt:
            # Preserve the instruction prefix in the frozen benchmark question.
            prompt = system_prompt.rstrip() + "\n\n" + prompt
        return Sample(
            input=prompt,
            target="",
            subset_key=str(record["subset"]),
            metadata={**record.get("metadata", {}), **identity},
        )

    def extract_answer(self, prediction: str, task_state: Any) -> str:
        del task_state
        return extract_code(prediction, self.EXTRACT_MODE)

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
        passed, details = evaluate_in_sandbox(
            self, filtered_prediction, case, timeout=self.TIMEOUT
        )
        score.value = {"acc": bool(passed), "pass@1": bool(passed)}
        score.explanation = f"{self.EVALUATOR}: {'Passed' if passed else 'Failed'}"
        score.metadata = {
            "execution_method": "remote_sandbox",
            "evaluator": self.EVALUATOR,
            "official_revision": self.OFFICIAL_REVISION,
            **details,
        }
        return score
