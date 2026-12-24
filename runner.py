import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


_NOISY_KEYS = {"embedding", "embeddings", "vector", "vectors"}


def _strip_noisy_fields(value):
    """Drop bulky fields (embedding vectors) from eval-log payloads."""
    if isinstance(value, dict):
        return {
            k: _strip_noisy_fields(v)
            for k, v in value.items()
            if k not in _NOISY_KEYS
        }
    if isinstance(value, list):
        return [_strip_noisy_fields(v) for v in value]
    return value


def _serialize_for_log(value):
    """Best-effort JSON-safe conversion for eval-log payloads."""
    value = _strip_noisy_fields(value)
    try:
        json.dumps(value, ensure_ascii=False, default=str)
        return value
    except (TypeError, ValueError):
        return str(value)


def append_eval_log(
    output_dir: Path,
    task_name: str,
    method_name: str,
    payload: dict,
    entries_accumulated: list,
) -> None:
    """Append one per-sample record to eval_log_readable.json (atomic rewrite)."""
    entries_accumulated.append(payload)
    readable_path = (
        Path(output_dir) / f"{task_name}_{method_name}_eval_log_readable.json"
    )
    tmp_path = readable_path.with_suffix(readable_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(entries_accumulated, f, ensure_ascii=False, indent=2, default=str)
    tmp_path.replace(readable_path)

try:
    from tqdm.auto import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

    def tqdm(iterable, **kwargs):
        return iterable


def write_live_stats(
    output_dir: Path,
    method_name: str,
    task_name: str,
    total: int,
    success: int,
    timer,
    total_steps_executed: int = 0,
    counted_step_samples: int = 0,
    total_hallucinated: int = 0,
    counted_hallucination_samples: int = 0,
) -> None:
    """Write running accuracy and timing for (method, task) to stats.json."""
    stats = {
        "task": task_name,
        "method": method_name,
        "total": total,
        "success": success,
        "accuracy": (success / total) if total else 0.0,
    }
    if counted_step_samples > 0:
        stats["avg_steps_executed"] = total_steps_executed / counted_step_samples
        stats["total_steps_executed"] = total_steps_executed
        stats["counted_step_samples"] = counted_step_samples
    if counted_hallucination_samples > 0:
        stats["hallucination_rate"] = (
            total_hallucinated / counted_hallucination_samples
        )
        stats["total_hallucinated"] = total_hallucinated
        stats["counted_hallucination_samples"] = counted_hallucination_samples

    if getattr(timer, "enabled", False):
        stage_avg = {}
        per_sample_sum = 0.0
        sample_total_avg = 0.0
        for key, values in timer.records.items():
            if not values:
                continue
            parts = key.split("/", 2)
            if len(parts) != 3:
                continue
            m, t, stage = parts
            if m != method_name or t != task_name:
                continue
            mean = sum(values) / len(values)
            stage_avg[stage] = mean
            if stage in {"retrieve", "generate", "update"}:
                per_sample_sum += mean
            if stage == "sample_total":
                sample_total_avg = mean
        stats["stage_avg_seconds"] = stage_avg
        stats["per_sample_avg_seconds"] = per_sample_sum
        stats["sample_total_avg_seconds"] = sample_total_avg

    stats_path = Path(output_dir) / f"{task_name}_{method_name}_stats.json"
    tmp_path = stats_path.with_suffix(stats_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    tmp_path.replace(stats_path)


def _compact_memory_snapshots(records: list) -> None:
    """Replace full `memory` snapshots (lists of records) with `memory_qids`.

    Other types (DC-RS cheatsheet, ExpeL rollout) are method state and are kept."""
    for rec in records:
        if isinstance(rec.get("memory"), list):
            snapshot = rec.pop("memory")
            if snapshot and "memory_qids" not in rec:
                rec["memory_qids"] = [
                    m.get("qid") for m in snapshot if isinstance(m, dict)
                ]


class Runner:
    def __init__(self, method, tasks, timer, output_dir, max_parallel_samples=1):
        self.method = method
        self.tasks = tasks
        self.timer = timer
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_parallel_samples = max(1, int(max_parallel_samples))

    def _apply_task_order(self, task, task_name, order_file):
        """Return (entries, meta) with entries in the order given by `order_file`.

        The file is a JSON object whose `indices` list holds positions into the
        task's natural order. Malformed files raise an error."""
        path = Path(order_file)
        if not path.exists():
            raise FileNotFoundError(f"--task-order-file not found: {path}")
        meta = json.loads(path.read_text(encoding="utf-8"))
        indices = meta.get("indices")
        if not isinstance(indices, list) or not indices:
            raise ValueError(f"{path}: 'indices' must be a non-empty list")

        declared_task = meta.get("task")
        if declared_task and declared_task != task_name:
            raise ValueError(
                f"{path}: order file is for task '{declared_task}', "
                f"but this run is on '{task_name}'"
            )

        all_entries = list(task.iter_entries())
        n = len(all_entries)
        bad = [i for i in indices if not isinstance(i, int) or i < 0 or i >= n]
        if bad:
            raise ValueError(
                f"{path}: {len(bad)} index/indices outside [0, {n}) "
                f"for task '{task_name}' (first offenders: {bad[:5]})"
            )
        if len(set(indices)) != len(indices):
            raise ValueError(f"{path}: 'indices' contains duplicates")

        return [all_entries[i] for i in indices], meta

    def run(
        self,
        update_memory=True,
        run_first_k=None,
        resume=False,
        memory_seed_file=None,
        task_order_file=None,
    ):
        results = []
        for task in self.tasks:
            task_name = task.name
            self.method.reset_task_state(task)
            total = 0
            success = 0
            total_steps_executed = 0
            counted_step_samples = 0
            total_hallucinated = 0
            counted_hallucination_samples = 0
            skip_n = 0
            seeded = False  # True once memory_seed_file has been loaded
            eval_log_entries: list = []

            # Memory seed: start from a saved memory file but run every entry.
            # Seed records are never written to the output directory.
            if memory_seed_file and not resume:
                seed_path = Path(memory_seed_file)
                if not seed_path.exists():
                    raise FileNotFoundError(
                        f"--memory-seed-file not found: {seed_path}"
                    )
                with seed_path.open() as f:
                    seed_records = [json.loads(line) for line in f if line.strip()]
                _compact_memory_snapshots(seed_records)
                self.method.memory.extend(seed_records)
                self.method.restore_state_from_memory(task)
                seeded = True
                print(
                    f"[Seed] {task_name}: loaded {len(seed_records)} records "
                    f"from {seed_path}; running holdout fresh (no skip)."
                )

            # Resume: reload saved records and skip finished samples.
            if resume:
                output_path = self.output_dir / task.memory_filename(self.method.name)
                if output_path.exists():
                    with output_path.open() as f:
                        existing = [json.loads(line) for line in f if line.strip()]
                    if existing:
                        _compact_memory_snapshots(existing)
                        self.method.memory.extend(existing)
                        # Count sample records only; some methods also write event rows
                        # (e.g. AWM-Online's workflow_induced).
                        def _is_sample_row(r):
                            ev = r.get("memory_event")
                            if not isinstance(ev, dict):
                                return True
                            t = ev.get("type")
                            if t is None:
                                return True
                            return t == "sample_observed"

                        sample_rows = [r for r in existing if _is_sample_row(r)]
                        skip_n = len(sample_rows)
                        for rec in sample_rows:
                            total += 1
                            s = rec.get("score", 0.0)
                            try:
                                success += int(float(s) >= 1.0)
                            except (TypeError, ValueError):
                                pass
                        self.method.restore_state_from_memory(task)
                        print(
                            f"[Resume] {task_name}: loaded {skip_n} records, "
                            f"accuracy so far {success}/{total} = "
                            f"{(success / total if total else 0):.3f}"
                        )

            limit = None
            if run_first_k is not None:
                limit = max(0, int(run_first_k))

            # A custom order fixes both membership and order of the stream.
            if task_order_file:
                entries, order_meta = self._apply_task_order(
                    task, task_name, task_order_file
                )
                entry_source = entries
                expected_total = len(entries)
                print(
                    f"[Order] {task_name}: '{order_meta.get('order', '?')}' "
                    f"from {task_order_file} -> {len(entries)} entries, "
                    f"first positions {order_meta['indices'][:5]}"
                )
            else:
                entry_source = task.iter_entries()
                expected_total = task.total_entries()
                if limit is not None and expected_total is not None:
                    expected_total = min(expected_total, limit)
                elif limit is not None and expected_total is None:
                    expected_total = limit
            progress = tqdm(
                entry_source,
                desc=f"{self.method.name}/{task_name}",
                unit="sample",
                total=expected_total,
                initial=skip_n,
                dynamic_ncols=True,
            )
            if not TQDM_AVAILABLE:
                print(
                    f"[Progress disabled] Install tqdm to show progress bar: "
                    f"{self.method.name}/{task_name}"
                )
            # Stateless methods may run samples concurrently on non-interactive
            # tasks. Evaluation, updates and writes stay on the main thread, in order.
            method_opt_in = bool(getattr(self.method, "supports_parallel_samples", False))
            task_is_interactive = hasattr(task, "step_episode")
            use_parallel = (
                self.max_parallel_samples > 1
                and method_opt_in
                and not task_is_interactive
            )
            iter_state = {
                "total": total,
                "success": success,
                "total_steps_executed": total_steps_executed,
                "counted_step_samples": counted_step_samples,
                "total_hallucinated": total_hallucinated,
                "counted_hallucination_samples": counted_hallucination_samples,
                "skipped": 0,
            }
            if use_parallel:
                self._run_entries_parallel(
                    task, task_name, progress, skip_n, limit,
                    update_memory, seeded, eval_log_entries, iter_state,
                )
            else:
                self._run_entries_sequential(
                    task, task_name, progress, skip_n, limit,
                    update_memory, seeded, eval_log_entries, iter_state,
                )
            total = iter_state["total"]
            success = iter_state["success"]
            total_steps_executed = iter_state["total_steps_executed"]
            counted_step_samples = iter_state["counted_step_samples"]
            total_hallucinated = iter_state["total_hallucinated"]
            counted_hallucination_samples = iter_state["counted_hallucination_samples"]

            accuracy = (success / total) if total else 0.0
            self.method.finalize_task_state(task)
            results.append(
                {
                    "task": task_name,
                    "method": self.method.name,
                    "total": total,
                    "success": success,
                    "accuracy": accuracy,
                    "avg_steps_executed": (
                        (total_steps_executed / counted_step_samples)
                        if counted_step_samples > 0
                        else None
                    ),
                    "total_steps_executed": total_steps_executed,
                    "counted_step_samples": counted_step_samples,
                    "hallucination_rate": (
                        (total_hallucinated / counted_hallucination_samples)
                        if counted_hallucination_samples > 0
                        else None
                    ),
                    "total_hallucinated": total_hallucinated,
                    "counted_hallucination_samples": counted_hallucination_samples,
                }
            )

            if not seeded and update_memory:
                output_path = self.output_dir / task.memory_filename(self.method.name)
                self.method.export_task_memory(task_name, output_path)
        return results

    # Per-sample helpers shared by the sequential and parallel paths.
    def _finalize_sample(
        self,
        *,
        task,
        task_name,
        entry,
        score,
        retrieved_memory_for_log,
        model_output_for_log,
        question_for_log,
        last_eval_info,
        token_totals,
        seeded,
        update_memory,
        eval_log_entries,
        iter_state,
    ):
        """Update counters and write the eval log, memory and live stats."""
        iter_state["success"] += int(score >= 1.0)
        if isinstance(last_eval_info, dict) and "steps_executed" in last_eval_info:
            try:
                step_count = int(last_eval_info.get("steps_executed", 0))
                iter_state["total_steps_executed"] += max(0, step_count)
                iter_state["counted_step_samples"] += 1
            except Exception:
                pass
        if isinstance(last_eval_info, dict) and "hallucinated" in last_eval_info:
            try:
                iter_state["total_hallucinated"] += int(
                    bool(last_eval_info.get("hallucinated", 0))
                )
                iter_state["counted_hallucination_samples"] += 1
            except Exception:
                pass

        qid = entry.get("qid") if isinstance(entry, dict) else None
        eval_payload = {
            "qid": qid if qid is not None else iter_state["total"],
            "task": task_name,
            "method": self.method.name,
            "question": _serialize_for_log(question_for_log),
            "retrieved_memory": _serialize_for_log(retrieved_memory_for_log),
            "model_output": _serialize_for_log(model_output_for_log),
            "score": score,
            "correct": bool(score >= 1.0) if score is not None else None,
            "reasoning_tokens_total":  token_totals.get("reasoning_tokens_total", 0),
            "completion_tokens_total": token_totals.get("completion_tokens_total", 0),
        }
        try:
            extra_ctx = self.method.export_eval_context(
                task, entry, retrieved_memory_for_log
            ) or {}
        except Exception as exc:
            extra_ctx = {"_export_eval_context_error": str(exc)}
        if extra_ctx:
            eval_payload["extra_context"] = _serialize_for_log(extra_ctx)
        append_eval_log(
            self.output_dir, task_name, self.method.name,
            eval_payload, eval_log_entries,
        )

        if not seeded and update_memory:
            output_path = self.output_dir / task.memory_filename(self.method.name)
            self.method.export_task_memory(task_name, output_path)
        write_live_stats(
            self.output_dir,
            self.method.name,
            task_name,
            iter_state["total"],
            iter_state["success"],
            self.timer,
            iter_state["total_steps_executed"],
            iter_state["counted_step_samples"],
            iter_state["total_hallucinated"],
            iter_state["counted_hallucination_samples"],
        )

    def _run_entries_sequential(
        self, task, task_name, progress, skip_n, limit,
        update_memory, seeded, eval_log_entries, iter_state,
    ):
        from utils.llm_client import (
            reset_call_accumulators, get_call_totals,
        )

        for entry in progress:
            if iter_state["skipped"] < skip_n:
                iter_state["skipped"] += 1
                continue
            if limit is not None and iter_state["total"] >= limit:
                break
            with self.timer.track(f"{self.method.name}/{task_name}/sample_total"):
                iter_state["total"] += 1
                inputs = task.build_inputs(entry)
                try:
                    reset_call_accumulators()
                except Exception:
                    pass

                retrieved_memory_for_log = None
                model_output_for_log = None
                question_for_log = None

                score = self.method.run_trial(
                    task=task, entry=entry, inputs=inputs,
                    timer=self.timer, update_memory=update_memory,
                )
                if score is None:
                    prompt = task.build_prompt(entry)
                    query = task.get_query(entry, inputs)
                    question_for_log = query
                    with self.timer.track(f"{self.method.name}/{task_name}/retrieve"):
                        memory = self.method.retrieve_memory(
                            task, query=query, entry=entry, **inputs
                        )
                    retrieved_memory_for_log = memory
                    with self.timer.track(f"{self.method.name}/{task_name}/generate"):
                        output = self.method.generate(
                            task, prompt, memory=memory, entry=entry, **inputs
                        )
                    model_output_for_log = output
                    score = task.evaluate_entry(output, entry)
                    feedback = "success" if score >= 1.0 else "failure"
                    if update_memory:
                        record = task.build_memory_record(
                            entry, output, feedback, score
                        )
                        with self.timer.track(f"{self.method.name}/{task_name}/update"):
                            self.method.update_memory(
                                task, output, record=record, entry=entry,
                                memory=memory, **inputs
                            )
                last_eval_info = getattr(task, "_last_eval_info", None)
                try:
                    token_totals = get_call_totals()
                except Exception:
                    token_totals = {}
                self._finalize_sample(
                    task=task, task_name=task_name, entry=entry, score=score,
                    retrieved_memory_for_log=retrieved_memory_for_log,
                    model_output_for_log=model_output_for_log,
                    question_for_log=question_for_log,
                    last_eval_info=last_eval_info,
                    token_totals=token_totals,
                    seeded=seeded, update_memory=update_memory,
                    eval_log_entries=eval_log_entries, iter_state=iter_state,
                )

    def _run_entries_parallel(
        self, task, task_name, progress, skip_n, limit,
        update_memory, seeded, eval_log_entries, iter_state,
    ):
        """Run retrieve + generate in a thread pool; evaluate and write in order."""
        from utils.llm_client import (
            reset_call_accumulators, get_call_totals,
        )

        # Collect the entries first so that all jobs can be submitted at once.
        entries: list = []
        for entry in progress:
            if iter_state["skipped"] < skip_n:
                iter_state["skipped"] += 1
                continue
            if limit is not None and len(entries) >= limit:
                break
            entries.append(entry)
        if not entries:
            return

        def _worker(entry):
            t_sample_start = time.perf_counter()
            inputs = task.build_inputs(entry)
            try:
                reset_call_accumulators()
            except Exception:
                pass
            prompt = task.build_prompt(entry)
            query = task.get_query(entry, inputs)
            t0 = time.perf_counter()
            memory = self.method.retrieve_memory(
                task, query=query, entry=entry, **inputs
            )
            t_retrieve = time.perf_counter() - t0
            t1 = time.perf_counter()
            output = self.method.generate(
                task, prompt, memory=memory, entry=entry, **inputs
            )
            t_generate = time.perf_counter() - t1
            try:
                token_totals = get_call_totals()
            except Exception:
                token_totals = {}
            return {
                "entry": entry,
                "inputs": inputs,
                "prompt": prompt,
                "query": query,
                "memory": memory,
                "output": output,
                "token_totals": token_totals,
                "t_retrieve": t_retrieve,
                "t_generate": t_generate,
                "t_sample_total": time.perf_counter() - t_sample_start,
            }

        with ThreadPoolExecutor(max_workers=self.max_parallel_samples) as ex:
            futures = [ex.submit(_worker, e) for e in entries]
            for fut in futures:
                res = fut.result()
                iter_state["total"] += 1
                # Record worker timings from the main thread (Timer is not thread-safe).
                if self.timer.enabled:
                    self.timer.records.setdefault(
                        f"{self.method.name}/{task_name}/retrieve", []
                    ).append(res["t_retrieve"])
                    self.timer.records.setdefault(
                        f"{self.method.name}/{task_name}/generate", []
                    ).append(res["t_generate"])
                # Evaluate on the main thread so `task._last_eval_info` is safe.
                eval_start = time.perf_counter()
                score = task.evaluate_entry(res["output"], res["entry"])
                last_eval_info = getattr(task, "_last_eval_info", None)
                if update_memory:
                    feedback = "success" if score >= 1.0 else "failure"
                    record = task.build_memory_record(
                        res["entry"], res["output"], feedback, score
                    )
                    t_upd = time.perf_counter()
                    self.method.update_memory(
                        task, res["output"], record=record, entry=res["entry"],
                        memory=res["memory"], **res["inputs"]
                    )
                    if self.timer.enabled:
                        self.timer.records.setdefault(
                            f"{self.method.name}/{task_name}/update", []
                        ).append(time.perf_counter() - t_upd)
                if self.timer.enabled:
                    sample_total = (
                        res["t_sample_total"]
                        + (time.perf_counter() - eval_start)
                    )
                    self.timer.records.setdefault(
                        f"{self.method.name}/{task_name}/sample_total", []
                    ).append(sample_total)
                self._finalize_sample(
                    task=task, task_name=task_name, entry=res["entry"],
                    score=score,
                    retrieved_memory_for_log=res["memory"],
                    model_output_for_log=res["output"],
                    question_for_log=res["query"],
                    last_eval_info=last_eval_info,
                    token_totals=res["token_totals"],
                    seeded=seeded, update_memory=update_memory,
                    eval_log_entries=eval_log_entries, iter_state=iter_state,
                )
