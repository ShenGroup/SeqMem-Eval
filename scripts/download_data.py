#!/usr/bin/env python3
"""Download datasets from the Hugging Face Hub into data/.

    python scripts/download_data.py               # datasets used in the paper
    python scripts/download_data.py MATH TACO     # other supported datasets

AIME2024, AIME2025 and GSM8K are downloaded on first use.
"""
from __future__ import annotations

import argparse
import shutil
from fnmatch import fnmatch
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download, list_repo_files

DATA = Path(__file__).resolve().parents[1] / "data"

# name: (repository, file patterns, target file or directory)
SOURCES = {
    "HumanEval": ("openai/openai_humaneval", ["*/test-*.parquet"], "HumanEval/test.parquet"),
    "MATH500": ("HuggingFaceH4/MATH-500", ["test.jsonl"], "MATH500/test.jsonl"),
    "MMLU-Pro": ("TIGER-Lab/MMLU-Pro", ["data/test-*.parquet"], "MMLU-Pro/test.parquet"),
    "APIBench": ("gorilla-llm/APIBench", ["*_eval.json", "*_api.jsonl"], "APIBench"),
    "MATH": ("EleutherAI/hendrycks_math", ["*/test-*.parquet"], "MATH"),
    "Omni-MATH": ("KbsdJames/Omni-MATH", ["test.jsonl"], "Omni-MATH/test.jsonl"),
    "TACO": ("BAAI/TACO", ["ALL/test-*.parquet"], "TACO/test.parquet"),
}
PAPER = ["HumanEval", "MATH500", "MMLU-Pro", "APIBench"]


def download(name: str, data_dir: Path) -> None:
    repo, patterns, target = SOURCES[name]
    files = sorted(f for f in list_repo_files(repo, repo_type="dataset") if any(fnmatch(f, p) for p in patterns))
    if not files:
        raise RuntimeError(f"No files matching {patterns} in {repo}")
    paths = [hf_hub_download(repo, f, repo_type="dataset") for f in files]
    out = data_dir / target
    if not out.suffix:
        for f, path in zip(files, paths):
            (out / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, out / f)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        if len(paths) == 1:
            shutil.copyfile(paths[0], out)
        else:
            pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True).to_parquet(out)
    print(f"{name}: {len(files)} file(s) from {repo} -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", metavar="DATASET", help=f"any of: {', '.join(SOURCES)}")
    ap.add_argument("--data-dir", type=Path, default=DATA)
    args = ap.parse_args()
    unknown = [d for d in args.datasets if d not in SOURCES]
    if unknown:
        ap.error(f"unknown dataset(s): {', '.join(unknown)}")
    for name in args.datasets or PAPER:
        download(name, args.data_dir)


if __name__ == "__main__":
    main()
