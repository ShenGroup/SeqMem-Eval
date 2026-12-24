#!/usr/bin/env python3
"""Evaluate saved memory states on a hold-out set, without memory updates.

    python scripts/holdout/run.py --model qwen3-8b --task MATH500 --method HistoryRAG

Runs one main.py process per checkpoint and writes trajectory.{csv,json}.
Use --method Baseline for the memory-free reference, and --memory-task to evaluate
the memory of another task (out-of-distribution hold-out).
"""
from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs import holdout as cfg  # noqa: E402
from scripts.holdout.aggregate import aggregate  # noqa: E402
from scripts.holdout.truncate_memory import truncate as truncate_memory  # noqa: E402


# ---- Shared embedding server ----

def _embed_server_alive(url: str, timeout: float = 1.0) -> bool:
    try:
        with urlopen(f"{url.rstrip('/')}/health", timeout=timeout) as resp:
            return resp.status == 200
    except (URLError, OSError, ValueError):
        return False


def _ensure_embed_server(url: str, model_name: str, log_path: Path, timeout: float = 120.0) -> None:
    """Start scripts/embed_server.py unless one is already running at `url`."""
    if _embed_server_alive(url):
        return
    port = url.rsplit(":", 1)[-1].split("/")[0]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # The lock keeps concurrent launchers from starting the same server twice.
    with open(Path(tempfile.gettempdir()) / f"seqmem_embed_server_{port}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _embed_server_alive(url):
            return
        log = open(log_path, "ab")
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "scripts" / "embed_server.py"),
             "--model", model_name, "--port", port, "--device", "cuda:0"],
            cwd=str(ROOT), stdout=log, stderr=log, start_new_session=True,
        )
        deadline = time.time() + timeout
        while time.time() < deadline:
            if _embed_server_alive(url):
                print(f"[embed_server] ready at {url} (pid={proc.pid})", flush=True)
                return
            if proc.poll() is not None:
                raise RuntimeError(f"embed_server exited early; see {log_path}")
            time.sleep(2)
        raise RuntimeError(f"embed_server did not become ready in {timeout}s; see {log_path}")


def add_common_args(ap: argparse.ArgumentParser, embed_port: int) -> None:
    ap.add_argument("--model", required=True, choices=sorted(cfg.MODEL_PROFILES))
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", required=True, choices=sorted(cfg.METHOD_FLAGS))
    ap.add_argument("--generation-model", default=None,
                    help="Serve the model from another endpoint, e.g. siliconflow/Qwen/Qwen3-8B.")
    ap.add_argument("--run-dir", type=Path, default=None,
                    help="Directory of the sequential run. Default: outputs/<model>/<task>.")
    ap.add_argument("--out-root", type=Path, default=None, help="Output directory.")
    ap.add_argument("--dry-run", action="store_true", help="Print the commands without running them.")
    ap.add_argument("--embed-server-url",
                    default=os.environ.get("EMBED_SERVER_URL", f"http://127.0.0.1:{embed_port}"),
                    help="Shared embedding server; started if it is not reachable.")
    ap.add_argument("--embed-server-count", type=int, default=1,
                    help="Number of embedding servers, on consecutive ports.")
    ap.add_argument("--no-embed-server", action="store_true",
                    help="Load the embedding model in every worker instead.")


def worker_env(args: argparse.Namespace, log_dir: Path) -> dict[str, str]:
    """Environment of the main.py workers; starts the embedding servers if needed."""
    profile = cfg.MODEL_PROFILES[args.model]
    env = os.environ.copy()
    for key, value in profile["env"].items():
        env.setdefault(key, value)
    if args.no_embed_server or args.dry_run:
        return env
    host, _, port = args.embed_server_url.rstrip("/").rpartition(":")
    urls = [f"{host}:{int(port) + i}" for i in range(max(1, args.embed_server_count))]
    for url in urls:
        _ensure_embed_server(url, profile["embedding_model"], log_dir / f"embed_server_{url.rsplit(':', 1)[1]}.log")
    env["EMBED_BACKEND"] = "remote_http"
    env["EMBED_SERVER_URL"] = ",".join(urls)
    if (args.generation_model or profile["generation_model"]).startswith(cfg.API_PREFIXES):
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


# ---- Memory states ----

def prepare_memory_file(run: Path, memory_task: str, method: str, step: int, task: str, work: Path) -> list[str]:
    """Seed file with the first `step` samples of a sequential run."""
    memory_method = cfg.MEMORY_METHOD.get(method, method)
    src = run / f"{memory_task}_{memory_method}_memory.jsonl"
    seed = work / "seed.jsonl"
    truncate_memory(src, step, seed, task=task)
    return ["--memory-seed-file", str(seed)]


def prepare_snapshot(run: Path, memory_task: str, step: int, task: str, work: Path) -> list[str]:
    """Working copy of the G-Memory snapshot taken after `step` samples."""
    root = cfg.snapshot_dir(run, memory_task)
    found = sorted(root.glob(f"step_{step:06d}_*")) or sorted(root.glob(f"final_{step:06d}_*"))
    if not found:
        raise FileNotFoundError(f"No G-Memory snapshot for step {step} under {root}")
    shutil.copytree(found[0], work / task / "AutoGen-GMemory")
    return ["--gmemory-persist-dir", str(work), "--gmemory-snapshot-every", "999999"]


# ---- Workers ----

def build_main_cmd(args: argparse.Namespace, task: str, out_dir: Path, data_file: Path | None,
                   extra: list[str]) -> list[str]:
    profile = {**cfg.MODEL_PROFILES[args.model], **cfg.MODEL_TASK_OVERRIDES.get((args.model, task), {})}
    cmd = [
        sys.executable, "main.py",
        "--tasks", task,
        "--method", args.method,
        "--generation-model", args.generation_model or profile["generation_model"],
        "--embedding-model", profile["embedding_model"],
        "--temperature", str(profile["temperature"]),
        "--openrouter-reasoning", profile["reasoning"],
        "--max-new-tokens", str(profile["max_new_tokens"]),
        "--timing",
        "--no-update-memory",
        "--output-dir", str(out_dir),
    ]
    if data_file is not None:
        cmd += ["--task-data-override", f"{task}={data_file}"]
    for key, value in cfg.method_flags(args.method, task).items():
        cmd += [f"--{key}", str(value)]
    return cmd + extra


def run_jobs(jobs: list[tuple[str, list[str]]], env: dict[str, str], log_dir: Path, max_parallel: int) -> int:
    """Run (name, command) jobs in parallel. Returns the number of failures."""
    log_dir.mkdir(parents=True, exist_ok=True)
    pending, running, failed = list(jobs), [], 0
    try:
        while pending or running:
            while pending and len(running) < max(1, max_parallel):
                name, cmd = pending.pop(0)
                log_path = log_dir / f"{name}.log"
                with log_path.open("w") as log:
                    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
                running.append((name, proc, log_path))
            done = [job for job in running if job[1].poll() is not None]
            for job in done:
                running.remove(job)
                name, proc, log_path = job
                failed += proc.returncode != 0
                status = "ok" if proc.returncode == 0 else f"FAILED (exit {proc.returncode}), see {log_path}"
                print(f"[done] {name}: {status}", flush=True)
            if not done:
                time.sleep(1.0)
    finally:
        for _, proc, _ in running:
            proc.terminate()
    return failed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, embed_port=9001)
    ap.add_argument("--memory-task", default=None,
                    help="Task whose memory is loaded, e.g. MATH500 for --task AIME2024. Default: --task.")
    ap.add_argument("--steps", default=None, help="Comma-separated checkpoints, overriding the config.")
    ap.add_argument("--max-parallel", type=int, default=9, help="Checkpoints evaluated at the same time.")
    ap.add_argument("--run-first-k", type=int, default=None, help="Evaluate only the first K hold-out samples.")
    args = ap.parse_args()

    task, method = args.task, args.method
    memory_task = args.memory_task or task
    if memory_task not in cfg.CHECKPOINT_STEPS:
        raise SystemExit(f"No checkpoints for {memory_task}; use --memory-task or extend configs/holdout.py.")
    if args.steps:
        steps = [int(s) for s in args.steps.split(",") if s.strip()]
    elif method == "Baseline":
        steps = [0]
    elif method == "AutoGen-GMemory":
        steps = cfg.GMEMORY_CHECKPOINT_STEPS[memory_task]
    else:
        steps = cfg.CHECKPOINT_STEPS[memory_task]

    run = args.run_dir or cfg.run_dir(args.model, memory_task)
    label = task if memory_task == task else f"{task}_from_{memory_task}"
    out_root = args.out_root or ROOT / "outputs" / "holdout" / args.model / label / method
    log_dir = ROOT / "logs" / "holdout" / args.model / label / method
    env = worker_env(args, log_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    work_root = Path(tempfile.mkdtemp(prefix="_work_", dir=out_root))

    jobs = []
    for step in steps:
        name = f"step_{step:06d}"
        work = work_root / name
        if method == "Baseline":
            extra = []
        elif method == "AutoGen-GMemory":
            extra = prepare_snapshot(run, memory_task, step, task, work)
        else:
            extra = prepare_memory_file(run, memory_task, method, step, task, work)
        if args.run_first_k is not None:
            extra += ["--run-first-k", str(args.run_first_k)]
        jobs.append((name, build_main_cmd(args, task, out_root / name, cfg.HOLDOUT_FILES.get(task), extra)))

    if args.dry_run:
        for name, cmd in jobs:
            print(f"[dry-run] {name}\n  " + " ".join(cmd))
        shutil.rmtree(work_root)
        return 0

    failed = run_jobs(jobs, env, log_dir, args.max_parallel)
    shutil.rmtree(work_root, ignore_errors=True)
    rows = aggregate(out_root, method=method, task=task)
    print(f"[aggregate] {len(rows)} checkpoints -> {out_root / 'trajectory.csv'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
