#!/usr/bin/env python3
"""Backward transfer (BWT) and forgetting of a sequential run.

    python scripts/bwt/run.py --model qwen3-8b --task HumanEval --method HistoryRAG

For every horizon t and sample tau, re-evaluates x_tau with the memory state
after tau + t updates. Acc(x_tau, M_tau) is read from the sequential run.
Results go to bwt.{csv,json}; finished pairs are skipped when the script is rerun.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs import holdout as cfg  # noqa: E402
from scripts.bwt.aggregate import aggregate  # noqa: E402
from scripts.holdout.run import (  # noqa: E402
    add_common_args,
    build_main_cmd,
    prepare_memory_file,
    prepare_snapshot,
    run_jobs,
    worker_env,
)
from scripts.holdout.truncate_memory import is_sample_row  # noqa: E402


def _load_records(memory_jsonl: Path, n: int) -> list[dict]:
    with memory_jsonl.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if is_sample_row(r)][:n]


def _first_attempt_score(rec: dict) -> float:
    attempts = ((rec.get("memory") or {}).get("rollout") or {}).get("attempts") or []
    if not attempts:
        raise ValueError(f"record {rec.get('qid')!r} has no rollout attempts")
    return float(attempts[0].get("score", 0.0))


def _snapshot_steps(root: Path, n: int) -> list[int]:
    steps = {int(p.name.split("_")[1]) for p in root.glob("*_*_*") if p.name.split("_")[1].isdigit()}
    return sorted(s for s in steps if s <= n)


def _build_vector_cache(records: list[dict], embed_url: str, out_npz: Path) -> None:
    """Encode all HistoryRAG records once, so that workers do not re-encode them."""
    import numpy as np
    import requests

    texts = [
        f"Q: {r.get('question', '')}\nA: {r.get('model_output', '')}\nFeedback: {r.get('feedback', '')}"
        for r in records
    ]
    vectors: list[list[float]] = []
    for i in range(0, len(texts), 8):
        for attempt in range(5):
            try:
                resp = requests.post(f"{embed_url}/embed", json={"texts": texts[i : i + 8], "normalize": True},
                                     timeout=300)
                resp.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        vectors.extend(resp.json()["embeddings"])
    np.savez(out_npz, qids=np.array([str(r.get("qid", f"_idx{i}")) for i, r in enumerate(records)]),
             vectors=np.asarray(vectors, dtype=np.float32))
    print(f"[vector cache] {len(texts)} records -> {out_npz}")


def _load_stream(task: str) -> list[dict]:
    path = cfg.BWT_STREAM[task][1]
    if path.suffix == ".parquet":
        import pandas as pd
        return pd.read_parquet(path).to_dict(orient="records")
    if path.suffix == ".json":
        return json.loads(path.read_text())
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, embed_port=9101)
    ap.add_argument("--ts", default=None, help="Comma-separated horizons, overriding the config.")
    ap.add_argument("--max-parallel", type=int, default=3, help="Evaluations running at the same time.")
    ap.add_argument("--first-tau", type=int, default=0)
    ap.add_argument("--last-tau", type=int, default=None, help="Inclusive upper bound on tau.")
    ap.add_argument("--tau-stride", type=int, default=1, help="Evaluate every n-th sample only.")
    ap.add_argument("--task-order-file", default=None,
                    help="Order file of the sequential run, if it used one: tau indexes the stream, not the dataset.")
    ap.add_argument("--no-resume", action="store_true", help="Re-run finished pairs.")
    args = ap.parse_args()

    task, method = args.task, args.method
    if task not in cfg.BWT_STREAM:
        raise SystemExit(f"No BWT settings for task {task}; add them to configs/holdout.py.")
    if method == "Baseline":
        raise SystemExit("BWT needs a method with memory.")
    ts = [int(t) for t in args.ts.split(",")] if args.ts else cfg.BWT_HORIZONS[task]

    run = args.run_dir or cfg.run_dir(args.model, task)
    out_root = args.out_root or ROOT / "outputs" / "bwt" / args.model / task / method
    log_dir = ROOT / "logs" / "bwt" / args.model / task / method
    out_root.mkdir(parents=True, exist_ok=True)

    memory_method = cfg.MEMORY_METHOD.get(method, method)
    memory_jsonl = run / f"{task}_{memory_method}_memory.jsonl"
    records = _load_records(memory_jsonl, cfg.BWT_STREAM[task][0])
    n = len(records)

    # Lag 0 must use the same number of attempts as the re-evaluations.
    tries = {m: int(cfg.METHOD_FLAGS[m].get("max-tries", 1)) for m in (method, memory_method)}
    first_attempt = tries[method] == 1 and tries[memory_method] > 1
    scores = [_first_attempt_score(r) if first_attempt else float(r.get("score", 0.0)) for r in records]
    (out_root / "orig_scores.json").write_text(json.dumps({
        "task": task, "method": method, "model": args.model, "n": n, "scores": scores,
        "lag0": "first_attempt" if first_attempt else "final_score",
    }, indent=2))

    stream = _load_stream(task)
    if args.task_order_file:
        order = json.loads(Path(args.task_order_file).read_text())["indices"]
        stream = [stream[i] for i in order]
    if len(stream) < n:
        raise SystemExit(f"{cfg.BWT_STREAM[task][1]} has {len(stream)} rows, expected at least {n}.")

    snapshots = []
    if method == "AutoGen-GMemory":
        snapshots = _snapshot_steps(cfg.snapshot_dir(run, task), n)
        if not snapshots:
            raise SystemExit(f"No G-Memory snapshots under {cfg.snapshot_dir(run, task)}")

    env = worker_env(args, log_dir)
    env["BWT_DISABLE_RECENCY_FALLBACK"] = "1"
    if method == "HistoryRAG" and "EMBED_SERVER_URL" in env and not (args.no_embed_server or args.dry_run):
        cache = out_root / "vectors_cache.npz"
        _build_vector_cache(records, env["EMBED_SERVER_URL"].split(",")[0], cache)
        env["BWT_HRAG_VECTOR_CACHE"] = str(cache)

    work_root = Path(tempfile.mkdtemp(prefix="_work_", dir=out_root))
    last_tau = n - 1 if args.last_tau is None else args.last_tau
    jobs = []
    for t in ts:
        for tau in range(args.first_tau, min(last_tau + 1, n - t), max(1, args.tau_stride)):
            out_dir = out_root / f"t{t:03d}" / f"tau{tau:06d}"
            if not args.no_resume and (out_dir / f"{task}_{method}_stats.json").exists():
                continue
            work = work_root / f"t{t:03d}_tau{tau:06d}"
            work.mkdir()
            step = tau + t
            if method == "AutoGen-GMemory":
                # Nearest snapshot; ties go to the later one.
                step = min(snapshots, key=lambda s: (abs(s - (tau + t)), -s))
                extra = prepare_snapshot(run, task, step, task, work)
            else:
                extra = prepare_memory_file(run, task, method, step, task, work)
            if task == "ALFWorld":
                sample = work / "sample.json"
                sample.write_text(json.dumps([stream[tau]]))
                extra += ["--alfworld-split", "id"]
            else:
                sample = work / "sample.jsonl"
                sample.write_text(json.dumps(stream[tau], default=str) + "\n")
            jobs.append((work.name, build_main_cmd(args, task, out_dir, sample, extra)))
            if not args.dry_run:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "meta.json").write_text(json.dumps({
                    "t": t, "tau": tau, "K_target": tau + t, "K_used": step, "K_diff": step - tau - t,
                }, indent=2))

    if args.dry_run:
        for name, cmd in jobs[:5]:
            print(f"[dry-run] {name}\n  " + " ".join(cmd))
        print(f"[dry-run] {len(jobs)} evaluations in total")
        shutil.rmtree(work_root)
        return 0

    print(f"[bwt] {args.model} / {task} / {method}: horizons {ts}, {len(jobs)} evaluations to run")
    failed = run_jobs(jobs, env, log_dir, args.max_parallel)
    shutil.rmtree(work_root, ignore_errors=True)
    aggregate(out_root, task=task, method=method, ts=ts)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
