#!/usr/bin/env python3
"""Aggregate BWT runs into bwt.csv and bwt.json.

Usage: python -m scripts.bwt.aggregate <out_root> <task> <method>
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable


def _read_stats_acc(stats_path: Path) -> float | None:
    if not stats_path.exists():
        return None
    try:
        d = json.loads(stats_path.read_text())
    except json.JSONDecodeError:
        return None
    acc = d.get("accuracy")
    if acc is None:
        return None
    try:
        return float(acc)
    except (TypeError, ValueError):
        return None


def aggregate(
    out_root: Path,
    *,
    task: str,
    method: str,
    ts: Iterable[int] | None = None,
) -> dict:
    out_root = Path(out_root)
    orig_blob = json.loads((out_root / "orig_scores.json").read_text())
    orig_scores: list[float] = orig_blob["scores"]

    if ts is None:
        ts = sorted({
            int(p.name[1:]) for p in out_root.glob("t*")
            if p.is_dir() and p.name.startswith("t") and p.name[1:].isdigit()
        })
    ts = sorted(set(int(t) for t in ts))

    rows = []
    detail: dict[int, list[dict]] = {}
    # acc_by_t[t][tau] = Acc(x_tau, s_{tau+t})
    acc_by_t: dict[int, dict[int, float]] = {}
    for t in ts:
        t_dir = out_root / f"t{t:03d}"
        if not t_dir.is_dir():
            continue
        pairs = []
        for tau_dir in sorted(t_dir.glob("tau*")):
            try:
                tau = int(tau_dir.name[3:])
            except ValueError:
                continue
            stats_path = tau_dir / f"{task}_{method}_stats.json"
            new_acc = _read_stats_acc(stats_path)
            if new_acc is None:
                continue
            if tau >= len(orig_scores):
                continue
            old_acc = orig_scores[tau]
            meta_path = tau_dir / "meta.json"
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            pairs.append({
                "tau": tau,
                "K_target": meta.get("K_target"),
                "K_used": meta.get("K_used"),
                "K_diff": meta.get("K_diff"),
                "acc_orig": old_acc,
                "acc_new": new_acc,
                "delta": new_acc - old_acc,
            })
            acc_by_t.setdefault(t, {})[tau] = new_acc
        detail[t] = pairs
        n = len(pairs)
        if n == 0:
            rows.append({
                "t": t, "n_pairs": 0,
                "B_t": 0.0, "norm_B_t": 0.0,
                "F_t": 0.0, "norm_F_t": 0.0,
                "n_leq_ts": len([tt for tt in ts if tt <= t]),
                "mean_orig": 0.0, "mean_new": 0.0,
            })
            continue
        sum_delta = sum(p["delta"] for p in pairs)
        # F(t): best accuracy over the evaluated states up to s_{tau+t}, minus the
        # accuracy at s_{tau+t}. Never negative, since s_{tau+t} is a candidate.
        leq_ts = [tt for tt in ts if tt <= t]
        sum_forget = 0.0
        n_forget = 0
        for p in pairs:
            tau = p["tau"]
            cands = [p["acc_orig"]]
            for tt in leq_ts:
                a = acc_by_t.get(tt, {}).get(tau)
                if a is not None:
                    cands.append(a)
            sum_forget += max(cands) - p["acc_new"]
            n_forget += 1
        rows.append({
            "t": t,
            "n_pairs": n,
            "B_t": sum_delta,
            "norm_B_t": sum_delta / n,
            "F_t": sum_forget,
            "norm_F_t": sum_forget / n_forget if n_forget else 0.0,
            "n_leq_ts": len(leq_ts),
            "mean_orig": sum(p["acc_orig"] for p in pairs) / n,
            "mean_new": sum(p["acc_new"] for p in pairs) / n,
        })

    csv_path = out_root / "bwt.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "t", "n_pairs", "B_t", "norm_B_t",
                "F_t", "norm_F_t", "n_leq_ts",
                "mean_orig", "mean_new",
            ],
        )
        w.writeheader()
        for r in rows:
            w.writerow({
                "t": r["t"],
                "n_pairs": r["n_pairs"],
                "B_t": f"{r['B_t']:.4f}",
                "norm_B_t": f"{r['norm_B_t']:.4f}",
                "F_t": f"{r['F_t']:.4f}",
                "norm_F_t": f"{r['norm_F_t']:.4f}",
                "n_leq_ts": r["n_leq_ts"],
                "mean_orig": f"{r['mean_orig']:.4f}",
                "mean_new": f"{r['mean_new']:.4f}",
            })

    json_path = out_root / "bwt.json"
    json_path.write_text(json.dumps({
        "task": task, "method": method,
        "model": orig_blob.get("model"),
        "n": orig_blob.get("n"),
        "rows": rows,
        "detail": {str(t): detail[t] for t in detail},
    }, indent=2))

    print(f"[aggregate] wrote {csv_path} and {json_path}")
    for r in rows:
        print(
            f"  t={r['t']:>3}  n={r['n_pairs']:>4}  "
            f"B(t)={r['B_t']:+.4f}  normB={r['norm_B_t']:+.4f}  "
            f"F(t)={r['F_t']:+.4f}  normF={r['norm_F_t']:+.4f}  "
            f"mean_orig={r['mean_orig']:.4f}  mean_new={r['mean_new']:.4f}"
        )
    return {"rows": rows, "detail": detail}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_root", type=Path)
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--ts", default=None)
    args = ap.parse_args()
    ts = [int(x) for x in args.ts.split(",")] if args.ts else None
    aggregate(args.out_root, task=args.task, method=args.method, ts=ts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
