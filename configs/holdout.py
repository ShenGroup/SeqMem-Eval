"""Settings of the hold-out and backward-transfer (BWT) evaluations.

Sequential runs are read from outputs/<model>/<task>/ (see README.md).
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
HOLDOUT = DATA / "holdout"


# ---- Models ----

# "env" holds sampling defaults; exported variables take precedence.
MODEL_PROFILES: dict[str, dict] = {
    "qwen3-8b": {
        "generation_model": "vllm/Qwen/Qwen3-8B",
        "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
        "temperature": 0.7,
        "reasoning": "off",
        "max_new_tokens": 2048,
        "env": {"OPENROUTER_TOP_P": "0.8", "OPENROUTER_TOP_K": "20"},
    },
    "minimax-m2.7": {
        "generation_model": "openrouter/minimax/minimax-m2.7",
        "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
        "temperature": 1.0,
        "reasoning": "low",
        "max_new_tokens": 16384,
        "env": {"OPENROUTER_TOP_P": "0.95", "OPENROUTER_PROVIDER": "minimax/fp8"},
    },
}

# Qwen3-8B uses reasoning on ALFWorld only.
MODEL_TASK_OVERRIDES: dict[tuple[str, str], dict] = {
    ("qwen3-8b", "ALFWorld"): {"reasoning": "on", "max_new_tokens": 8192},
}

# Models behind an API; evaluation workers then need no GPU.
API_PREFIXES = ("vllm/", "openrouter/", "siliconflow/", "dashscope/", "openai/")


# ---- Methods ----

_EXPEL = {"top-k": 3, "batch-update-size": 8, "max-num-rules": 20}

# main.py flags; they must match the sequential run.
METHOD_FLAGS: dict[str, dict[str, str | int]] = {
    "Baseline": {},
    "ExpRecent": {"top-k": 3},
    "AllHistory": {"top-k": 10},
    "HistoryRAG": {"top-k": 3},
    "AWM-Online": {"top-k": 3, "induce-steps": 1},
    "DC-RS": {"top-k": 3},
    "ExpeL-Online-ST": _EXPEL,
    "ExpeL-Online-MT": {**_EXPEL, "max-tries": 3},
    "ExpeL-Online-MT-tries1": {**_EXPEL, "max-tries": 1},
    "AutoGen-GMemory": {
        "successful-topk": 2,
        "failed-topk": 1,
        "insights-topk": 10,
        "gmemory-fidelity": "legacy",
    },
}

# Methods evaluated with the memory of another method.
MEMORY_METHOD = {"ExpeL-Online-MT-tries1": "ExpeL-Online-MT"}


def method_flags(method: str, task: str) -> dict[str, str | int]:
    flags = dict(METHOD_FLAGS[method])
    if task == "ALFWorld":
        flags.update({"alfworld-max-steps": 30, "alfworld-fewshot-num": 1})
        if method == "AutoGen-GMemory":
            flags["gmemory-fidelity"] = "high"
    return flags


# ---- Hold-out evaluation ----

# Tasks that are not listed (e.g. AIME2024) are evaluated on their own data.
HOLDOUT_FILES: dict[str, Path] = {
    "HumanEval": HOLDOUT / "humaneval.jsonl",
    "MATH500": HOLDOUT / "math.jsonl",
    "MMLU-Pro-Engineering": HOLDOUT / "mmlu_pro_engineering.jsonl",
    "MMLU-Pro-Physics": HOLDOUT / "mmlu_pro_physics.jsonl",
    "APIBench-HF": HOLDOUT / "apibench_hf.jsonl",
    "ALFWorld": HOLDOUT / "alfworld.json",
}

# Memory states to evaluate: nine evenly spaced points of the task stream.
CHECKPOINT_STEPS: dict[str, list[int]] = {
    "HumanEval": [10, 30, 40, 60, 70, 90, 100, 120, 130],
    "MATH500": [56, 111, 167, 222, 278, 333, 389, 444, 500],
    "MMLU-Pro-Engineering": [97, 194, 291, 388, 485, 582, 679, 776, 873],
    "MMLU-Pro-Physics": [130, 260, 390, 520, 650, 780, 910, 1040, 1170],
    "APIBench-HF": [101, 202, 304, 405, 506, 607, 709, 810, 911],
    "ALFWorld": [16, 31, 47, 62, 78, 93, 109, 124, 140],
}

# G-Memory is evaluated at the nearest saved snapshot.
GMEMORY_CHECKPOINT_STEPS: dict[str, list[int]] = {
    "HumanEval": [10, 30, 40, 60, 70, 90, 100, 120, 130],
    "MATH500": [50, 100, 150, 200, 300, 350, 400, 450, 500],
    "MMLU-Pro-Engineering": [100, 200, 300, 400, 500, 600, 700, 800, 873],
    "MMLU-Pro-Physics": [100, 300, 400, 500, 700, 800, 900, 1000, 1170],
    "APIBench-HF": [100, 200, 300, 400, 500, 600, 700, 800, 911],
    "ALFWorld": [20, 30, 50, 60, 80, 90, 110, 120, 140],
}


# ---- BWT evaluation ----

BWT_HORIZONS: dict[str, list[int]] = {
    "HumanEval": [1, 2, 4, 8, 16, 32],
    "MATH500": [1, 2, 4, 8, 16, 32, 64, 128],
    "ALFWorld": [1, 2, 4, 8, 16, 32],
}

# Length and source file of the task stream.
BWT_STREAM: dict[str, tuple[int, Path]] = {
    "HumanEval": (132, DATA / "HumanEval" / "test.parquet"),
    "MATH500": (500, DATA / "MATH500" / "test.jsonl"),
    "ALFWorld": (140, DATA / "alfworld" / "alfworld_tasks_suffix_indist.json"),
}


# ---- Locations ----

def run_dir(model: str, task: str) -> Path:
    """Output directory of the sequential runs of (model, task)."""
    return ROOT / "outputs" / model / task


def snapshot_dir(run: Path, task: str) -> Path:
    """G-Memory snapshots of a sequential run."""
    return run / ".gmemory" / "_snapshots" / task / "AutoGen-GMemory"
