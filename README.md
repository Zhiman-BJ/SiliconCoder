<h1 align="center">SiliconCoder</h1>

<p align="center"><strong>Learning to Code Professionally across the Semiconductor Design Flow</strong></p>

<p align="center">
  <strong><a href="https://arxiv.org/abs/2612.09384">📄 Paper</a></strong> &nbsp;|&nbsp;
  <strong><a href="https://albertwyp.github.io/SiliconCoder/">🌐 Project Page</a></strong> &nbsp;|&nbsp;
  <strong><a href="https://huggingface.co/zhiman-ai/SiliconCoder">🤗 Model</a></strong>
</p>

## Introduction

**SiliconCoder** is a 27B-parameter model for semiconductor coding, from writing RTL to editing SPICE netlists and implementing design-rule checks. Its training questions draw on the source code and documentation of **21 open-source tools** across six stages of chip design. The model first learns from verified teacher solutions, then trains on its own verified answers and repairs.

- **Hardware coding.** SiliconCoder achieves **70.93%** average pass@1 across ten benchmarks, up from 52.47% for Qwen3.8-27B and within 0.04 points of its teacher, Kimi K3.
- **Tool-specific coding.** The largest gains over the base model are on PyHDL-Eval (**+46.13 points**) and Rule2DRC (**+44.80 points**).
- **Reasoning efficiency.** Average output length falls from 13,423 to 8,432 tokens per problem, including reasoning, a **37.2% reduction**.

| Directory | What you can do |
| --- | --- |
| [data/](data/README.md) | Check out pinned source repositories, build task plans and generate verified question–answer pairs. A Yosys example follows a task from its blueprint through synthesis checks. |
| [sft/](sft/README.md) | Launch Stage 1 fine-tuning, inspect the Stage 2 sampling schedule and generate a repair candidate from a failed solution. |
| [evaluation/](evaluation/README.md) | Score saved NetlistBench responses and integrate the benchmark adapters with EvalScope. The guide lists the cases, subsets and toolchain for each benchmark. |

## News

- **2026-12-12** — The [SiliconCoder model weights](https://huggingface.co/zhiman-ai/SiliconCoder) are now available on Hugging Face. We also released the code for data synthesis, training, and evaluation.
- **2026-12-06** — We submitted the SiliconCoder paper to arXiv. [Read the paper](https://arxiv.org/abs/2612.09384)

## Evaluation results

Zero-shot pass@1 (%) on the ten benchmarks in Table 1. Each benchmark contributes equally to the average. [Paper](https://arxiv.org/abs/2612.09384)

| Benchmark | Qwen3.8-27B (base) | InCoder-32B | Muse Glimmer 30B | MiniMax-M3 | Tencent Hy3 | DeepSeek-V4-Pro | Gemini 3.0 Flash | Claude Sonnet 5.0 | GPT-5.6 Sol | Kimi K3 (teacher) | SiliconCoder S1 | SiliconCoder S2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CVDP-static | 43.71 | 33.11 | 39.40 | 57.95 | 59.60 | 57.28 | 56.95 | 59.27 | 65.89 | 57.28 | 51.32 | 59.60 |
| VerilogEval-v2 | 77.81 | 60.13 | 82.64 | 81.35 | 88.42 | 89.71 | 50.48 | 66.56 | 94.21 | 91.32 | 84.57 | 87.46 |
| RTLLM-v2 | 65.12 | 60.47 | 65.12 | 76.74 | 74.42 | 79.07 | 79.07 | 69.77 | 79.07 | 74.42 | 76.74 | 79.07 |
| VHDLBench | 70.87 | 69.90 | 73.79 | 71.84 | 75.24 | 83.50 | 86.89 | 83.50 | 84.47 | 83.01 | 77.18 | 77.67 |
| PyHDL-Eval | 19.64 | 30.56 | 49.80 | 35.22 | 41.47 | 53.67 | 67.06 | 60.62 | 74.50 | 61.90 | 67.26 | 65.77 |
| NetlistBench | 69.81 | 39.41 | 83.05 | 75.62 | 82.84 | 77.97 | 68.96 | 79.42 | 75.62 | 85.31 | 86.93 | 83.82 |
| Pluto | 62.07 | 38.79 | 64.66 | 68.10 | 68.10 | 68.10 | 76.72 | 72.41 | 79.31 | 68.97 | 68.10 | 75.00 |
| Rule2DRC | 4.90 | 6.50 | 5.80 | 12.80 | 16.10 | 34.60 | 32.10 | 44.30 | 75.50 | 44.80 | 42.00 | 49.70 |
| CreativEval | 71.67 | 55.00 | 70.83 | 71.67 | 78.33 | 88.33 | 85.00 | 84.17 | 94.17 | 83.33 | 76.67 | 80.83 |
| ChipBench | 39.10 | 30.08 | 40.60 | 46.62 | 50.38 | 50.38 | 47.37 | 57.14 | 46.62 | 59.40 | 47.37 | 50.38 |
| **Average** | **52.47** | **42.40** | **57.57** | **59.79** | **63.49** | **68.26** | **65.06** | **67.72** | **76.94** | **70.97** | **67.81** | **70.93** |

## Quick start

Set `NETLIST_CASES` and `NETLIST_PREDICTIONS` to your case and prediction files, then run the scorer from the repository root.

```bash
python3 evaluation/run_netlistbench.py \
  --cases "$NETLIST_CASES" \
  --predictions "$NETLIST_PREDICTIONS"
```

Predictions are matched by case ID. [Prediction format](evaluation/README.md#score-saved-netlistbench-predictions)

For full evaluations, the repository includes EvalScope adapters for all ten paper benchmarks, including CreativEval and ChipBench. Supply the corresponding case bundles and, for executable tasks, the required simulator or EDA sandbox. [Benchmark coverage and setup](evaluation/README.md#paper-benchmarks)

## Data and training

**Building tasks and reference answers.** For each tool, a knowledge tree links functions to source code, manuals and development records. A task plan identifies what the question tests and which evidence supports its answer. For a single-function task, the implementation supplies the reference. For tasks spanning multiple functions, we check the proposed answer against the relevant implementations. Across four collection rounds, validation errors guide which functions to revisit. The paper uses 19,354 training tasks and 3,416 validation tasks. [Data pipeline and Yosys example](data/README.md)

**Stage 1 · Verified Teacher Distillation.** Kimi K3 receives the question alone and generates a solution. We check the reasoning and final answer against the reference and fine-tune Qwen3.8-27B on the accepted demonstrations. [Stage 1 training recipe](sft/README.md)

**Stage 2 · Self-Selection and Ground-Truth-Guided Repair.** S1 attempts each selected task three times. When an attempt passes, we keep a verified student solution. When all three fail, the student uses the reference to diagnose its error, then continues solving with the reference removed. The curriculum gradually gives more weight to difficult tasks and verified repairs. [Curriculum settings](sft/s2_curriculum.json) · [Repair components](sft/repair/)

## Citation

```bibtex
@article{gao2026siliconcoder,
  title   = {SiliconCoder: Learning to Code Professionally across the Semiconductor Design Flow},
  author  = {Gao, Hongcheng and Wei, Yipeng and Li, Hongda and Zhou, Xinyi and Wen, Jianwei and
             Li, Yi and Sun, Shuo and Lei, Yu and Li, Weiheng and Wang, Yajiao},
  journal = {arXiv preprint arXiv:2612.09384},
  year    = {2026}
}
```
