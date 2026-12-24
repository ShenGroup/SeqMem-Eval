#!/usr/bin/env python3
"""Trajectory metrics for sequential runs and hold-out evaluations.

    python scripts/metrics.py online outputs/qwen3-8b/MATH500/MATH500_HistoryRAG_memory.jsonl
    python scripts/metrics.py holdout outputs/holdout/qwen3-8b/MATH500/HistoryRAG/trajectory.json

BWT and forgetting are computed by scripts/bwt/run.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def online_metrics(scores: list[float], warmup: float = 0.1) -> dict:
    """OnlineAcc, PED, MER and r_min of the cumulative accuracy curve.

    The extrema ignore the first `warmup` fraction of the stream, where the
    cumulative accuracy is still dominated by a few samples.
    """
    total, curve = 0.0, []
    for i, score in enumerate(scores, 1):
        total += score
        curve.append(total / i)
    n = len(curve)
    start = max(1, round(warmup * n))
    window = curve[start - 1 :]
    low = min(window)
    return {
        "n": n,
        "OnlineAcc": curve[-1],
        "PED": max(window) - curve[-1],
        "MER": curve[-1] - low,
        "r_min": (start + window.index(low)) / n,
    }


def holdout_metrics(points: list[tuple[int, float]]) -> dict:
    """Final hold-out accuracy and least-squares slope over (step / T, accuracy)."""
    points = sorted(p for p in points if p[0] > 0)
    last = points[-1][0]
    xs = [step / last for step, _ in points]
    ys = [acc for _, acc in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else float("nan")
    return {"checkpoints": len(points), "HoldOutAcc": ys[-1], "Trend_HO": slope}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["online", "holdout"])
    ap.add_argument("files", nargs="+", type=Path, help="*_memory.jsonl (online) or trajectory.json (holdout)")
    ap.add_argument("--first-n", type=int, default=None, help="online: use only the first N samples")
    ap.add_argument("--warmup", type=float, default=0.1, help="online: fraction ignored for the extrema")
    args = ap.parse_args()
    for path in args.files:
        if args.kind == "online":
            records = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
            scores = [float(r["score"]) for r in records if r.get("score") is not None]
            result = online_metrics(scores[: args.first_n], args.warmup)
        else:
            rows = json.loads(path.read_text(encoding="utf-8"))
            result = holdout_metrics([(r["step"], r["accuracy"]) for r in rows if r.get("status") == "ok"])
        print(path, " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in result.items()))


if __name__ == "__main__":
    main()
