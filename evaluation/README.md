# Hardware coding evaluation

Evaluate SiliconCoder on the ten hardware coding benchmarks in Table 1 of the [paper](https://arxiv.org/abs/2612.09384). Run the commands below from the repository root with Python 3.11.

## Setup

| Task | Dependencies |
| --- | --- |
| Score saved NetlistBench answers | Python standard library |
| Run NetlistBench inference and scoring | `pip install 'evalscope==1.15.1'` |
| Run any of the nine executable benchmarks | `pip install 'evalscope[sandbox]==1.15.1' 'ms-enclave==0.0.9'`, Docker, and a compatible Linux image |

Supply the frozen case JSONL for the selected benchmark. Each record contains the question and scoring inputs. For executable benchmarks, the sandbox image must provide the tools at the paths used by the case harness. For example, RTLLM-v2 calls Icarus Verilog at `/opt/iverilog-v12/bin/iverilog`. Full case bundles and images are supplied separately by the user.

## Run inference and scoring

Set `MODEL_NAME` and `MODEL_API_URL` to your served model and OpenAI-compatible base URL. Set `EVALSCOPE_API_KEY` if authentication is required. Serve SiliconCoder with its released chat template, support for `chat_template_kwargs`, a 262,144-token context window and a 65,536-token output budget.

```bash
python evaluation/run_paper.py --benchmark NetlistBench --cases "$NETLIST_CASES" \
  --model "$MODEL_NAME" --api-url "$MODEL_API_URL"
```

For executable tasks, also pass the sandbox image containing the benchmark toolchain:

```bash
python evaluation/run_paper.py --benchmark RTLLM-v2 --cases "$RTLLM_CASES" \
  --model "$MODEL_NAME" --api-url "$MODEL_API_URL" --sandbox-image "$RTLLM_IMAGE"
```

The runner checks the full bundle's subset counts and case IDs. For a partial bundle, add `--sample`. Predictions, scores and reports are written under `outputs/` by default.

## Score saved NetlistBench predictions

Provide one JSONL prediction per case, with the matching `id` and a `prediction` string containing the final answer.

```bash
python evaluation/run_netlistbench.py --cases "$NETLIST_CASES" \
  --predictions "$NETLIST_PREDICTIONS" > verdicts.jsonl
```

## Paper benchmarks

Each benchmark reports zero-shot pass@1. Table 1 averages the ten percentages with equal weight. [Evaluation settings](settings.json) lists the benchmark names, subset sizes, seed and decoding parameters.
