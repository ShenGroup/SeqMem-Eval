<div align="center">

# SeqMem-Eval

**Is One Score Enough? Rethinking the Evaluation of Sequentially Evolving LLM Memory**

Songwei Dong<sup>1\*</sup>, Zihan Chen<sup>1\*</sup>, Chengshuai Shi<sup>2</sup>, Peng Wang<sup>1</sup>, Jundong Li<sup>1</sup>, Cong Shen<sup>1</sup>

<sup>1</sup>University of Virginia &nbsp; <sup>2</sup>Princeton University &nbsp; <sup>\*</sup>Equal contribution

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b8bbe.svg)](https://iclr.cc/)
[![arXiv](https://img.shields.io/badge/arXiv-2605.15384-b31b1b.svg)](https://arxiv.org/abs/2605.15384)
[![Python](https://img.shields.io/badge/python-3.10-3776ab.svg)](https://www.python.org/)

</div>

This is the official repository of *Is One Score Enough? Rethinking the Evaluation of Sequentially Evolving LLM Memory*, accepted to **ICLR 2027**.

<p align="center">
  <img src="assets/framework.png" alt="Overview of SeqMem-Eval" width="100%">
</p>

LLM agents increasingly rely on an external memory that evolves over a stream of tasks. Such memory is usually judged by a single number: final hold-out accuracy or cumulative online accuracy. SeqMem-Eval looks at how the memory behaves along the way.

| Dimension | Metric | What it measures |
|---|---|---|
| Online utility | OnlineAcc | Final cumulative online accuracy |
| | PED | Drop from the peak of the online curve to its end |
| | MER | Recovery from the lowest point of the online curve |
| | r<sub>min</sub> | Position of the lowest point in the stream |
| Hold-out generalization | HoldOutAcc | Accuracy of the final memory on unseen samples |
| | Trend<sub>HO</sub> | Slope of hold-out accuracy as the memory evolves |
| Backward transfer | BWT(t) | Effect of t later updates on earlier samples |
| | IV | Immediate validity of an update, BWT(1) |
| Forgetting | F(t) | Loss of accuracy that was reached before |
| Efficiency | Tokens, runtime | Cost of the sequential run |

## Installation

```bash
git clone https://github.com/ShenGroup/SeqMem-Eval.git
cd SeqMem-Eval
conda create -n seqmem python=3.10 -y && conda activate seqmem
pip install -r requirements.txt
cp .env.example .env    # add the API keys you need
```

The prefix of `--generation-model` selects the backend:

| Prefix | Backend |
|---|---|
| `vllm/` | Local `vllm serve` endpoint (`VLLM_BASE_URL`, default `http://127.0.0.1:8100/v1`) |
| `openrouter/`, `openai/`, `siliconflow/`, `dashscope/` | API providers, with keys from `.env` |
| none | Hugging Face model loaded in the process |

## Data

```bash
python scripts/download_data.py                   # HumanEval, MATH500, MMLU-Pro, APIBench
alfworld-download --data-dir data/alfworld        # ALFWorld games
```

The hold-out splits are included in `data/holdout/`, and the ALFWorld task lists in `data/alfworld/`.

| Task | Stream | Hold-out | Flags for the stream |
|---|---:|---:|---|
| `HumanEval` | 132 | 32 | `--run-first-k 132` |
| `MATH500` | 500 | 280 | |
| `MMLU-Pro-Engineering` | 873 | 96 | `--run-first-k 873` |
| `MMLU-Pro-Physics` | 1170 | 129 | `--run-first-k 1170` |
| `APIBench-HF` | 911 | 120 | |
| `ALFWorld` | 140 | 24 | `--alfworld-split id` |

`--run-first-k` keeps the stream disjoint from the hold-out split. Also supported: `AIME2024`, `AIME2025`, `GSM8K`, `MATH`, `Omni-MATH`, `MMLU-Pro-Math`, `APIBench-TF`, `APIBench-TH`, `TACO`, and `BFCL-MultiTurnBase` (`pip install bfcl-eval`).

## Usage

The example evaluates HistoryRAG with Qwen3-8B on MATH500. The model can be served locally, in an environment with `requirements-vllm.txt`:

```bash
vllm serve Qwen/Qwen3-8B --port 8100 --reasoning-parser qwen3
```

**1. Sequential run.** Processes the stream sample by sample and updates the memory after each one.

```bash
export OPENROUTER_TOP_P=0.8 OPENROUTER_TOP_K=20    # sampling settings, used by all API backends
python main.py --tasks MATH500 --method HistoryRAG --top-k 3 \
  --generation-model vllm/Qwen/Qwen3-8B --temperature 0.7 \
  --openrouter-reasoning off --max-new-tokens 2048 \
  --timing --output-dir outputs/qwen3-8b/MATH500
```

Results are saved after every sample; add `--resume` to continue an interrupted run. `*_memory.jsonl` holds the memory, `*_stats.json` the accuracy and runtime, and `*_eval_log_readable.json` the inputs, outputs and generated tokens of every sample.

**2. Hold-out evaluation.** Freezes the memory at nine checkpoints and evaluates each on the hold-out split.

```bash
python scripts/holdout/run.py --model qwen3-8b --task MATH500 --method HistoryRAG
python scripts/holdout/run.py --model qwen3-8b --task MATH500 --method Baseline      # memory-free reference
python scripts/holdout/run.py --model qwen3-8b --task AIME2024 --memory-task MATH500 --method HistoryRAG    # out-of-distribution
```

**3. Backward transfer and forgetting.** Re-evaluates earlier samples with later memory states (`HumanEval`, `MATH500`, `ALFWorld`). Use `--tau-stride` to evaluate a subset.

```bash
python scripts/bwt/run.py --model qwen3-8b --task MATH500 --method HistoryRAG
```

**4. Metrics.** Step 3 writes BWT(t) and F(t) to `outputs/bwt/<model>/<task>/<method>/bwt.csv`. The trajectory metrics come from:

```bash
python scripts/metrics.py online outputs/qwen3-8b/MATH500/MATH500_HistoryRAG_memory.jsonl
python scripts/metrics.py holdout outputs/holdout/qwen3-8b/MATH500/HistoryRAG/trajectory.json
```

Steps 2 and 3 read the run from `outputs/<model>/<task>/`, start a shared embedding server on the first visible GPU, and take the model and method settings from `configs/holdout.py`.

## Methods

| Method | `--method` | Flags used in the paper |
|---|---|---|
| Memory-free | `Baseline` | |
| ExpRecent (k=3) | `ExpRecent` | `--top-k 3` |
| ExpRecent (k=10) | `AllHistory` | `--top-k 10` |
| ExpRAG | `HistoryRAG` | `--top-k 3` |
| DC-RS | `DC-RS` | `--top-k 3` |
| AWM | `AWM-Online` | `--top-k 3 --induce-steps 1` |
| ExpeL-ST | `ExpeL-Online-ST` | `--top-k 3 --batch-update-size 8 --max-num-rules 20` |
| ExpeL-MT | `ExpeL-Online-MT` | same as ExpeL-ST, plus `--max-tries 3` |
| G-Memory | `AutoGen-GMemory` | `--successful-topk 2 --failed-topk 1 --insights-topk 10 --gmemory-fidelity legacy` |

- **G-Memory** also needs `--gmemory-persist-dir outputs/<model>/<task>/.gmemory` and `--gmemory-snapshot-every` (10 for HumanEval and ALFWorld, 50 for MATH500, 100 otherwise). It resumes from this directory if it exists; add `--gmemory-reset` to start over.
- **ALFWorld** is supported by `Baseline`, `AWM-Online`, `ExpeL-Online-ST`, `ExpeL-Online-MT` and `AutoGen-GMemory` (with `--gmemory-fidelity high`). For Qwen3-8B it uses `--openrouter-reasoning on --max-new-tokens 8192`.
- **`ExpeL-Online-MT-tries1`** evaluates the ExpeL-MT memory with a single attempt per sample in steps 2 and 3.

To add a method, implement `retrieve_memory`, `generate` and `update_memory` from `methods/base_method.py` and register it in `methods/__init__.py`. To add a task, follow `tasks/base_task.py` and register it in `tasks/__init__.py`.

> **Note.** HumanEval, TACO and DC-RS execute model-generated Python code in a subprocess without a sandbox. Run them in an isolated environment.

## Citation

```bibtex
@misc{dong2026scoreenoughrethinkingevaluation,
  title={Is One Score Enough? Rethinking the Evaluation of Sequentially Evolving LLM Memory},
  author={Songwei Dong and Zihan Chen and Chengshuai Shi and Peng Wang and Jundong Li and Cong Shen},
  year={2026},
  eprint={2605.15384},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2605.15384},
}
```

## Acknowledgements

This repository builds on ideas, prompts and evaluation code from [ExpeL](https://github.com/LeapLabTHU/ExpeL), [Dynamic Cheatsheet](https://github.com/suzgunmirac/dynamic-cheatsheet), [Agent Workflow Memory](https://github.com/zorazrw/agent-workflow-memory), [G-Memory](https://github.com/bingreeky/GMemory), [ALFWorld](https://github.com/alfworld/alfworld) and [Gorilla](https://github.com/ShishirPatil/gorilla). We thank the authors.
