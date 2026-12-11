"""Regression checks for request settings, case identity and scoring failures."""
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

EVALUATION = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EVALUATION), str(EVALUATION / "adapters/source/semi"),
                str(EVALUATION / "adapters/source/pyhdl")]
from evalscope import TaskConfig
from evalscope.api.registry import get_benchmark

from run_paper import ADAPTERS, SETTINGS, check_cases, generation_config
from evalscope_semi.benchmarks import cvdp_official, frozen_hdl
from evalscope_semi.benchmarks.verilog_eval_v2_official import prepare_official_candidate
from evalscope_semi.benchmarks.code_extraction import extract_code, final_answer


class PaperEvaluationTest(unittest.TestCase):
    def test_generation_settings(self):
        self.assertEqual(set(SETTINGS["benchmarks"]), set(ADAPTERS))
        self.assertEqual(sum(s["instances"] for s in SETTINGS["benchmarks"].values()), 5581)
        for bench in SETTINGS["benchmarks"]:
            with self.subTest(bench=bench):
                row = SETTINGS["benchmarks"][bench]
                self.assertEqual(sum(row["subset_counts"].values()), row["instances"])
                cfg = generation_config(bench)
                expected = {"CreativEval": (0.3, 0.95), "ChipBench": (0.85, 0.95)}.get(bench, (0, 1))
                self.assertEqual((cfg["temperature"], cfg["top_p"]), expected)
                self.assertEqual((cfg["n"], cfg["seed"], cfg["max_tokens"]), (1, 42, 65536))
                self.assertEqual((cfg["retries"], cfg["timeout"]), (2, 7200))
                self.assertEqual(cfg["extra_body"]["chat_template_kwargs"],
                                 {"enable_thinking": True, "reasoning_effort": "xhigh"})

    def test_adapters_and_case_identity(self):
        config = TaskConfig(model="fixture", eval_type="mock_llm")
        for module, name in ADAPTERS.values():
            importlib.import_module(module if "." in module else "evalscope_semi.benchmarks." + module)
            adapter = get_benchmark(name, config)
            first = {"id": "1", "subset": "one"}
            second = {"id": "1", "subset": "two"}
            for row in (first, second):
                state = SimpleNamespace(metadata=adapter.remember_case(row))
                self.assertIs(adapter.lookup_case(state), row)
            with self.assertRaises(ValueError):
                adapter.remember_case(first)

    def test_partial_or_duplicate_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.jsonl"
            row = json.dumps({"id": "a", "subset": "easy"}) + "\n"
            path.write_text(row, encoding="utf-8")
            self.assertEqual(check_cases(path, ["easy"], None), 1)
            with self.assertRaises(ValueError):
                check_cases(path, ["easy", "hard"], 1)
            path.write_text(row * 2, encoding="utf-8")
            with self.assertRaises(ValueError):
                check_cases(path, ["easy"], 2)

    def test_prefilled_thinking_and_verilog_body_completion(self):
        answer = "assign zero = 0;\nendmodule"
        self.assertEqual(final_answer("draft\n</think>\n\n" + answer), answer)
        literal = 'initial $display("</think>");'
        self.assertEqual(final_answer(literal), literal)
        case = {"subset": "code-complete-iccad2023", "output": {"prefix": "module TopModule;"}}
        body = "// module TopModule: complete the body below\n" + answer
        self.assertIs(prepare_official_candidate(case, body)[0], case)
        self.assertEqual(prepare_official_candidate(case, "module TopModule; endmodule")[0]["output"]["prefix"], "")

    def test_env_cannot_start_frozen_tool(self):
        row = {"id": "sample", "subset": "default", "input": {"prompt": "Example"},
               "output": {"path": "test.v"}, "harness": {"files": {"input.txt": ""},
               "commands": [["/usr/bin/env", "/nonexistent/fixture-pytest"]]}}
        script = frozen_hdl.build_sandbox_script(row, "", 5)
        result = subprocess.run([sys.executable, "-c", script], text=True, capture_output=True, check=True)
        with self.assertRaisesRegex(RuntimeError, "executable could not start"):
            frozen_hdl.parse_sandbox_result(result.stdout)

    def test_cvdp_multifile_assignment(self):
        case = {"output": {"context": {"rtl/top.sv": "", "rtl/helper.sv": ""}}}
        top, helper = "module top; helper u(); endmodule", "module helper; endmodule"
        answer = f"```sv\n{helper}\n```\n```sv\n{top}\n```"
        self.assertEqual(cvdp_official.candidate_files(case, answer),
                         {"rtl/top.sv": top, "rtl/helper.sv": helper})
        combined = helper + "\n" + top
        self.assertEqual(cvdp_official.candidate_files(case, combined),
                         {"rtl/top.sv": combined, "rtl/helper.sv": ""})

    def test_hdl_submission_and_transport_errors(self):
        modules = "module sub; endmodule\nmodule top; sub u(); endmodule"
        self.assertEqual(extract_code(f"```verilog\n{modules}\n```", "verilog"), modules)
        self.assertEqual(final_answer("<think>unfinished"), "")
        for harness in (frozen_hdl, cvdp_official):
            with self.subTest(harness=harness.__name__):
                with self.assertRaises(RuntimeError):
                    harness.parse_sandbox_result(harness.RESULT_MARKER + '{"infrastructure_error":"FileNotFoundError"}')
                with self.assertRaises(ValueError):
                    harness.parse_sandbox_result("missing result")
                self.assertFalse(harness.parse_sandbox_result(harness.RESULT_MARKER + '{"passed":false}')["passed"])


if __name__ == "__main__":
    unittest.main()
