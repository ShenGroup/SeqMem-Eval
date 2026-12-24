#!/usr/bin/env python3
"""Keep the first K sample records of a memory JSONL.

Event rows between samples (e.g. AWM-Online's `workflow_induced`) are kept.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def is_sample_row(rec: dict) -> bool:
    ev = rec.get("memory_event")
    if not isinstance(ev, dict):
        return True
    return ev.get("type") in (None, "sample_observed")


def truncate(src: str | Path, k: int, dst: str | Path, task: str | None = None) -> int:
    """Write the first `k` samples of `src` to `dst` and return the number of rows.

    Methods only read records of the current task, so `task` relabels the records
    when the memory is evaluated on another task.
    """
    src_p = Path(src)
    dst_p = Path(dst)
    if not src_p.exists():
        raise FileNotFoundError(f"source memory file not found: {src_p}")
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    dst_p.parent.mkdir(parents=True, exist_ok=True)

    samples_seen = 0
    written = 0
    with src_p.open() as f_in, dst_p.open("w") as f_out:
        for line in f_in:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            rec = json.loads(line)
            is_sample = is_sample_row(rec)
            if is_sample and samples_seen >= k:
                break
            if task is not None and rec.get("task") != task:
                rec["task"] = task
                line = json.dumps(rec, ensure_ascii=False)
            f_out.write(line)
            f_out.write("\n")
            written += 1
            if is_sample:
                samples_seen += 1
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", help="memory JSONL of a sequential run")
    ap.add_argument("k", type=int, help="number of sample records to keep")
    ap.add_argument("dst", help="output JSONL")
    ap.add_argument("--task", default=None, help="relabel the records to this task")
    args = ap.parse_args()
    n = truncate(args.src, args.k, args.dst, task=args.task)
    print(f"[truncate] wrote {n} rows (first {args.k} samples) -> {args.dst}")


if __name__ == "__main__":
    main()
