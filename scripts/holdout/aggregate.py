#!/usr/bin/env python3
"""Collect per-checkpoint stats into trajectory.{csv,json}.

Reads <out_root>/step_<NNNNNN>/<task>_<method>_stats.json.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List


def aggregate(out_root: Path, method: str, task: str) -> List[dict]:
    out_root = Path(out_root)
    rows: list[dict] = []
    for step_dir in sorted(out_root.glob("step_*")):
        if not step_dir.is_dir():
            continue
        try:
            step = int(step_dir.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        stats_path = step_dir / f"{task}_{method}_stats.json"
        if not stats_path.exists():
            matches = list(step_dir.glob("*_stats.json"))
            if not matches:
                rows.append({"step": step, "status": "missing"})
                continue
            stats_path = matches[0]
        with stats_path.open() as f:
            stats = json.load(f)
        rows.append(
            {
                "step": step,
                "status": "ok",
                "method": stats.get("method", method),
                "task": stats.get("task", task),
                "accuracy": stats.get("accuracy"),
                "total": stats.get("total"),
                "success": stats.get("success"),
                "per_sample_avg_seconds": stats.get("per_sample_avg_seconds"),
                "sample_total_avg_seconds": stats.get("sample_total_avg_seconds"),
                "stage_avg_seconds": stats.get("stage_avg_seconds"),
            }
        )

    rows.sort(key=lambda r: r["step"])

    csv_path = out_root / "trajectory.csv"
    json_path = out_root / "trajectory.json"
    if rows:
        fieldnames = [
            "step", "status", "method", "task", "accuracy",
            "total", "success",
            "per_sample_avg_seconds", "sample_total_avg_seconds",
        ]
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)
    with json_path.open("w") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_root", type=Path)
    ap.add_argument("--method", required=True)
    ap.add_argument("--task", required=True)
    args = ap.parse_args()
    rows = aggregate(args.out_root, method=args.method, task=args.task)
    for r in rows:
        print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
