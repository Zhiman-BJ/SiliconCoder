"""Evaluate a SiliconCoder chat endpoint on a frozen paper benchmark bundle."""
from collections import Counter
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SETTINGS = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))
ADAPTERS = {
    "CVDP-static": ("cvdp", "cvdp_static_v1_1_0"),
    "VerilogEval-v2": ("verilog_eval_v2", "verilog_eval_v2"),
    "RTLLM-v2": ("rtllm_v2", "rtllm_v2_iverilog"),
    "VHDLBench": ("vhdlbench", "vhdlbench"),
    "PyHDL-Eval": ("evalscope_semi_pyhdl.benchmark", "pyhdl_eval"),
    "NetlistBench": ("netlistbench", "netlistbench"),
    "Pluto": ("pluto", "pluto"),
    "Rule2DRC": ("rule2drc", "rule2drc"),
    "CreativEval": ("creativeval_functionality", "creativeval_functionality"),
    "ChipBench": ("chipbench_verilog", "chipbench_verilog"),
}


def generation_config(benchmark):
    row = SETTINGS["benchmarks"][benchmark]
    return {
        "temperature": row["temperature"],
        "top_p": row["top_p"],
        "max_tokens": SETTINGS["max_output_tokens"],
        "seed": SETTINGS["seed"],
        "n": SETTINGS["responses_per_case"],
        "timeout": SETTINGS["request_timeout_seconds"],
        # EvalScope counts the initial call in its retry budget.
        "retries": 1 + SETTINGS["retries"],
        "extra_body": {"chat_template_kwargs": {
            "enable_thinking": SETTINGS["thinking"],
            "reasoning_effort": SETTINGS["siliconcoder_reasoning_effort"],
        }},
    }


def check_cases(path, subsets, expected, subset_counts=None):
    keys = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            subset = row.get("subset", "default")
            key = subset, row.get("id")
            if subset not in subsets or not isinstance(key[1], str) or not key[1].strip():
                raise ValueError(f"{path}:{number}: invalid subset or case ID {key!r}")
            if key in keys:
                raise ValueError(f"{path}:{number}: duplicate case {key!r}")
            keys.add(key)
    if not keys or (expected is not None and len(keys) != expected):
        raise ValueError(f"Expected {expected or 'one or more'} cases, got {len(keys)}")
    if expected and {subset for subset, _ in keys} != set(subsets):
        raise ValueError("Frozen bundle does not cover all configured paper subsets")
    actual = Counter(subset for subset, _ in keys)
    if subset_counts is not None and actual != subset_counts:
        raise ValueError(f"Frozen subset counts differ: expected {subset_counts}, got {dict(actual)}")
    return len(keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=ADAPTERS, required=True)
    parser.add_argument("--cases", required=True, type=Path, help="Merged frozen adapter JSONL")
    parser.add_argument("--model", required=True, help="Served SiliconCoder model name")
    parser.add_argument("--api-url", required=True, help="OpenAI-compatible base URL")
    parser.add_argument("--sandbox-image", help="EvalScope-compatible Docker image with the benchmark toolchain")
    parser.add_argument("--work-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--sample", action="store_true", help="Allow a partial benchmark for a smoke test")
    args = parser.parse_args()
    if args.cases.suffix != ".jsonl" or not args.cases.is_file():
        parser.error("--cases must name an existing .jsonl file")
    hdl = args.benchmark != "NetlistBench"
    if hdl and not args.sandbox_image:
        parser.error("HDL evaluation requires --sandbox-image")
    from evalscope import TaskConfig, run_task
    from evalscope.api.registry import BENCHMARK_REGISTRY

    for package in ("semi", "pyhdl"):
        sys.path.insert(0, str(HERE / "adapters" / "source" / package))
    module, name = ADAPTERS[args.benchmark]
    importlib.import_module(module if "." in module else "evalscope_semi.benchmarks." + module)
    meta = BENCHMARK_REGISTRY[name]
    expected = None if args.sample else SETTINGS["benchmarks"][args.benchmark]["instances"]
    subset_counts = None if args.sample else SETTINGS["benchmarks"][args.benchmark]["subset_counts"]
    count = check_cases(args.cases, meta.subset_list, expected, subset_counts)
    sandbox = {"enabled": False}
    if hdl:
        sandbox = {"enabled": True, "engine": "docker", "default_config": {
            "image": args.sandbox_image, "tools_config": {"python_executor": {}},
        }}
    config = TaskConfig(
        model=args.model, api_url=args.api_url, api_key=os.environ.get("EVALSCOPE_API_KEY", "EMPTY"),
        eval_type="openai_api", model_args={"max_retries": 0}, datasets=[name],
        dataset_args={name: {"dataset_id": str(args.cases.resolve()),
                             "few_shot_num": SETTINGS["few_shot"], "prompt_template": SETTINGS["user_prompt"]}},
        seed=SETTINGS["seed"], repeats=1, ignore_errors=False, sandbox=sandbox,
        eval_batch_size=1, generation_config=generation_config(args.benchmark),
        work_dir=str(args.work_dir),
    )
    report = run_task(config)[name]
    if (report.primary_metric is None or any(metric.num != count for metric in report.metrics)
            or (report.execution_summary and report.execution_summary.incomplete)):
        raise RuntimeError(f"Incomplete {args.benchmark} report, expected {count} scored cases")
    print(f"{args.benchmark}: {count} cases, score {report.primary_metric.score:.4f}")


if __name__ == "__main__":
    main()
