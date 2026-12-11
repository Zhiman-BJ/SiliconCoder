"""Shared loading and scoring conventions for frozen benchmark records."""
from typing import Any

from evalscope.api.benchmark import DefaultDataAdapter

from .code_extraction import final_answer


class CaseAdapter(DefaultDataAdapter):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.reformat_subset = True
        self._cases = {}

    def load_from_disk(self, use_local_loader: bool = False):
        return super().load_from_disk(use_local_loader=True)

    def remember_case(self, record):
        subset = record.get("subset", "default")
        key = subset, record["id"]
        if key in self._cases:
            raise ValueError(f"Duplicate evaluation case: {key!r}")
        self._cases[key] = record
        return {"case_subset": subset, "case_id": record["id"]}

    def lookup_case(self, task_state):
        meta = task_state.metadata
        return self._cases[meta["case_subset"], meta["case_id"]]

    def filter_prediction(self, prediction, task_state):
        output = task_state.output
        if output is None or output.stop_reason in {"model_length", "content_filter"}:
            raise RuntimeError("Endpoint did not return a scorable completion")
        return super().filter_prediction(final_answer(prediction), task_state)
