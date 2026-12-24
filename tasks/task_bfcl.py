"""BFCL multi_turn_base: multi-turn tool use over simulated Python backends.

Upstream: https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard
Data comes from `data/bfcl/` if present, else from the installed `bfcl-eval` package.

Scoring is simplified: the final backend state must equal a ground-truth replay, and
the ground-truth calls must be a subsequence of the executed calls.
"""

import ast
import copy
import importlib
import json
import re
from pathlib import Path

from tasks.base_task import BaseTask


# BFCL class -> module under bfcl_eval.eval_checker.multi_turn_eval.func_source_code
_CLASS_MODULE_MAP = {
    "GorillaFileSystem": "gorilla_file_system",
    "MessageAPI": "message_api",
    "MathAPI": "math_api",
    "TradingBot": "trading_bot",
    "TravelAPI": "travel_booking",
    "TicketAPI": "ticket_api",
    "TwitterAPI": "posting_api",
    "VehicleControlAPI": "vehicle_control",
}

# BFCL class -> file under multi_turn_func_doc
_CLASS_FUNC_DOC_MAP = {
    "GorillaFileSystem": "gorilla_file_system.json",
    "MessageAPI": "message_api.json",
    "MathAPI": "math_api.json",
    "TradingBot": "trading_bot.json",
    "TravelAPI": "travel_booking.json",
    "TicketAPI": "ticket_api.json",
    "TwitterAPI": "posting_api.json",
    "VehicleControlAPI": "vehicle_control.json",
}

_FUNC_SOURCE_ROOT = "bfcl_eval.eval_checker.multi_turn_eval.func_source_code"

# Current file name first, then the older one.
_DATASET_BASENAMES = (
    "BFCL_v4_multi_turn_base.json",
    "BFCL_v3_multi_turn_base.json",
)


def _bfcl_package_data_root():
    """Return the data directory of the installed bfcl-eval package, or None."""
    try:
        import bfcl_eval  # noqa: F401
    except ImportError:
        return None
    try:
        root = Path(importlib.import_module("bfcl_eval").__file__).parent / "data"
    except Exception:
        return None
    return root if root.is_dir() else None


def _extract_tag_content(text, tag_name):
    if not text:
        return ""
    start = f"<{tag_name}>"
    end = f"</{tag_name}>"
    if start not in text or end not in text:
        return ""
    try:
        return text.split(start, 1)[1].split(end, 1)[0].strip()
    except Exception:
        return ""


def _strip_code_fences(text):
    # Remove code fences but keep the inner code.
    return re.sub(r"```[a-zA-Z0-9_+\-]*\s*\n?|\n?```", "\n", str(text or ""))


def parse_function_calls(text):
    """Extract Python call expressions from a model response, in order.

    Accepts the official list format, bare calls, one call per line, and calls
    inside <trajectory> tags or code fences. Other statements are dropped.
    """
    if not text:
        return []
    body = _extract_tag_content(text, "trajectory") or text
    body = _strip_code_fences(body).strip("`\n ")
    calls = []

    # As in BFCL's decode_execute_prompting: wrap in [...] and parse as one expression.
    probes = [body]
    if body and not body.startswith("["):
        probes.append("[" + body.rstrip(",;") + "]")
    for probe in probes:
        try:
            expr = ast.parse(probe, mode="eval")
        except SyntaxError:
            continue
        nodes = []
        if isinstance(expr.body, (ast.List, ast.Tuple)):
            nodes = list(expr.body.elts)
        elif isinstance(expr.body, ast.Call):
            nodes = [expr.body]
        for node in nodes:
            if isinstance(node, ast.Call):
                try:
                    calls.append(ast.unparse(node))
                except Exception:
                    continue
        if calls:
            return calls

    # Fallback: several statements.
    try:
        tree = ast.parse(body)
    except SyntaxError:
        tree = None
    if tree is not None:
        for node in tree.body:
            if isinstance(node, ast.Expr):
                val = node.value
                if isinstance(val, ast.Call):
                    try:
                        calls.append(ast.unparse(val))
                    except Exception:
                        continue
                elif isinstance(val, (ast.List, ast.Tuple)):
                    for elt in val.elts:
                        if isinstance(elt, ast.Call):
                            try:
                                calls.append(ast.unparse(elt))
                            except Exception:
                                continue
        if calls:
            return calls

    # Fallback: line by line.
    for raw in body.splitlines():
        line = raw.strip().rstrip(",;")
        if not line or line.startswith("#"):
            continue
        try:
            e = ast.parse(line, mode="eval")
        except SyntaxError:
            continue
        if isinstance(e.body, ast.Call):
            try:
                calls.append(ast.unparse(e.body))
            except Exception:
                continue
    return calls


def _flatten_ground_truth(entry):
    """Return the ground-truth calls of all turns as one list."""
    gt = entry.get("ground_truth")
    if gt is None:
        gt = entry.get("path")
    out = []
    if isinstance(gt, list):
        for turn in gt:
            if isinstance(turn, list):
                out.extend(str(c) for c in turn)
            elif isinstance(turn, str):
                out.append(turn)
    return out


def _normalize_call_string(call_str):
    """Normalize a call string so that formatting differences do not matter."""
    try:
        expr = ast.parse(str(call_str), mode="eval")
    except SyntaxError:
        return str(call_str).strip()
    if not isinstance(expr.body, ast.Call):
        return str(call_str).strip()
    node = expr.body
    if isinstance(node.func, ast.Attribute):
        fn_name = node.func.attr
    elif isinstance(node.func, ast.Name):
        fn_name = node.func.id
    else:
        try:
            fn_name = ast.unparse(node.func)
        except Exception:
            fn_name = "?"
    pos = []
    for a in node.args:
        try:
            pos.append(ast.unparse(a))
        except Exception:
            pos.append("?")
    kw = []
    for k in node.keywords:
        try:
            kw.append((k.arg or "", ast.unparse(k.value)))
        except Exception:
            continue
    kw.sort(key=lambda x: x[0])
    parts = pos + [f"{k}={v}" for k, v in kw]
    return f"{fn_name}(" + ", ".join(parts) + ")"


def _is_subsequence(needles, haystack):
    """Check that needles appear in order; both lists must be normalized."""
    idx = 0
    for item in haystack:
        if idx < len(needles) and item == needles[idx]:
            idx += 1
    return idx == len(needles)


def _load_backend_class(class_name):
    module_name = _CLASS_MODULE_MAP.get(class_name)
    if module_name is None:
        raise RuntimeError(
            f"Unknown BFCL backend class '{class_name}'. "
            "Update _CLASS_MODULE_MAP in tasks/task_bfcl.py if upstream added a new one."
        )
    try:
        module = importlib.import_module(f"{_FUNC_SOURCE_ROOT}.{module_name}")
    except ImportError as exc:
        raise RuntimeError(
            "BFCL task requires `pip install bfcl-eval`. "
            f"Failed to import {_FUNC_SOURCE_ROOT}.{module_name}: {exc}"
        ) from exc
    cls = getattr(module, class_name, None)
    if cls is None:
        for attr in dir(module):
            if attr.lower() == class_name.lower():
                cls = getattr(module, attr)
                break
    if cls is None:
        raise RuntimeError(
            f"Class '{class_name}' not found in {_FUNC_SOURCE_ROOT}.{module_name}"
        )
    return cls


def _instantiate_backends(involved_classes, initial_config):
    """Instantiate each involved class and load the entry's scenario."""
    backends = {}
    for cls_name in involved_classes:
        cls = _load_backend_class(cls_name)
        inst = cls()
        scenario = (initial_config or {}).get(cls_name, {})
        if hasattr(inst, "_load_scenario"):
            try:
                inst._load_scenario(copy.deepcopy(scenario))
            except Exception as exc:
                raise RuntimeError(
                    f"{cls_name}._load_scenario failed: {exc}"
                ) from exc
        else:
            # Fallback: assign attributes directly.
            for key, value in scenario.items():
                try:
                    setattr(inst, key, copy.deepcopy(value))
                except Exception:
                    continue
        backends[cls_name] = inst
    return backends


def _build_exec_globals(backends):
    """Map method names to bound backend methods; on a name clash the later one wins."""
    g = {"__builtins__": {"True": True, "False": False, "None": None}}
    for inst in backends.values():
        for attr in dir(inst):
            if attr.startswith("_"):
                continue
            fn = getattr(inst, attr)
            if callable(fn):
                g[attr] = fn
        # Also allow attribute-style calls such as `GorillaFileSystem.ls(...)`.
        g[inst.__class__.__name__] = inst
    return g


def _exec_one_call(call_str, backends):
    """Execute one call string. Returns (ok, result or error text)."""
    try:
        expr = ast.parse(str(call_str), mode="eval")
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"
    if not isinstance(expr.body, ast.Call):
        return False, "not a function call"
    code = compile(expr, "<bfcl_call>", "eval")
    try:
        result = eval(code, _build_exec_globals(backends))
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, result


def _serialize_state(inst):
    """Return a JSON-safe snapshot of a backend's public attributes."""
    out = {}
    for k, v in vars(inst).items():
        if k.startswith("_"):
            continue
        try:
            json.dumps(v)
        except (TypeError, ValueError):
            out[k] = repr(v)
        else:
            out[k] = v
    return out


class BFCLMultiTurnBaseTask(BaseTask):
    name = "BFCL-MultiTurnBase"
    prompt_key = "bfcl_multi_turn"
    action_mode = True

    def __init__(
        self,
        prompt_file=None,
        data_file=None,
        max_steps_per_turn=20,
        max_steps=80,
    ):
        self.prompt_file = prompt_file
        root = Path(__file__).resolve().parents[1]
        self.local_data_root = root / "data" / "bfcl"
        self.data_file = Path(data_file) if data_file else None
        self._dataset_root = None  # directory of the dataset file
        self._dataset_basename = None  # e.g. "BFCL_v4_multi_turn_base.json"
        self.max_steps_per_turn = int(max_steps_per_turn)
        self.max_steps = int(max_steps)
        self.debug_eval = False

        self._entries = None
        self._func_schemas_by_class = {}
        self._episode_state = None
        self._last_eval_info = {}

    # Dataset

    def _resolve_data_file(self):
        """Pick the dataset file: explicit argument, data/bfcl/, then the package data."""
        if self.data_file is not None and self.data_file.is_file():
            return self.data_file
        if self.local_data_root.is_dir():
            for name in _DATASET_BASENAMES:
                candidate = self.local_data_root / name
                if candidate.is_file():
                    return candidate
        pkg_root = _bfcl_package_data_root()
        if pkg_root is not None:
            for name in _DATASET_BASENAMES:
                candidate = pkg_root / name
                if candidate.is_file():
                    return candidate
        raise RuntimeError(
            "BFCL multi_turn_base dataset not found. Either install "
            "`bfcl-eval` (which ships the data under its package dir) or "
            "drop BFCL_v4_multi_turn_base.json into data/bfcl/."
        )

    def _read_json_rows(self, path):
        rows = []
        with path.open("r", encoding="utf-8") as f:
            head = f.read(1)
            f.seek(0)
            if head == "[":
                rows = json.load(f)
            else:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        return rows

    def _load_ground_truth_map(self, dataset_root, basename):
        """Return {id: [[call, ...], ...]} from possible_answer/."""
        pa_path = dataset_root / "possible_answer" / basename
        if not pa_path.is_file():
            return {}
        out = {}
        for row in self._read_json_rows(pa_path):
            rid = row.get("id")
            if rid is None:
                continue
            gt = row.get("ground_truth")
            if gt is not None:
                out[rid] = gt
        return out

    def _load_func_schemas(self, dataset_root, class_names):
        """Return {class name: [function schema, ...]}."""
        base = dataset_root / "multi_turn_func_doc"
        out = {}
        for cls in class_names:
            if cls in self._func_schemas_by_class:
                out[cls] = self._func_schemas_by_class[cls]
                continue
            fname = _CLASS_FUNC_DOC_MAP.get(cls)
            if fname is None:
                continue
            path = base / fname
            if not path.is_file():
                continue
            try:
                schemas = self._read_json_rows(path)
            except Exception:
                schemas = []
            self._func_schemas_by_class[cls] = schemas
            out[cls] = schemas
        return out

    def _load_entries(self):
        if self._entries is not None:
            return
        data_path = self._resolve_data_file()
        self._dataset_root = data_path.parent
        self._dataset_basename = data_path.name
        rows = self._read_json_rows(data_path)
        gt_map = self._load_ground_truth_map(self._dataset_root, self._dataset_basename)
        for row in rows:
            rid = row.get("id")
            if rid in gt_map and not row.get("ground_truth"):
                row["ground_truth"] = gt_map[rid]
        self._entries = rows

    def iter_entries(self):
        self._load_entries()
        for idx, item in enumerate(self._entries):
            row = dict(item)
            row["_qid"] = str(row.get("id", idx))
            yield row

    def total_entries(self):
        self._load_entries()
        return len(self._entries)

    # Prompt and inputs

    def _collect_user_messages(self, entry):
        """Concatenate the user messages of each turn."""
        turns = entry.get("question") or []
        user_turns = []
        for turn in turns:
            parts = []
            if isinstance(turn, list):
                for msg in turn:
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        parts.append(str(msg.get("content", "")).strip())
            elif isinstance(turn, str):
                parts.append(turn.strip())
            user_turns.append("\n".join(p for p in parts if p))
        return user_turns

    def _render_turns(self, user_turns):
        lines = []
        for i, t in enumerate(user_turns):
            lines.append(f"[Turn {i + 1}] {t}")
        return "\n".join(lines)

    def _entry_function_schemas(self, entry):
        """Return the function schemas shown to the model.

        Uses `entry.function` if set, else the docs of the involved classes minus the
        excluded functions.
        """
        baked = entry.get("function") or []
        if baked:
            return list(baked)
        if self._dataset_root is None:
            self._load_entries()
        involved = list(entry.get("involved_classes") or [])
        raw_excluded = entry.get("excluded_function")
        if isinstance(raw_excluded, dict):
            # Older format: skip list per class.
            skip_by_class = {k: set(v or []) for k, v in raw_excluded.items()}
            flat_skip = set()
        else:
            # Current format: flat list of function names.
            skip_by_class = {}
            flat_skip = set(raw_excluded or [])
        by_class = self._load_func_schemas(self._dataset_root, involved)
        schemas = []
        for cls in involved:
            skip = skip_by_class.get(cls, set()) | flat_skip
            for s in by_class.get(cls, []):
                if s.get("name") in skip:
                    continue
                schemas.append(s)
        return schemas

    def _render_functions(self, entry):
        """Render the function schemas for the prompt."""
        funcs = self._entry_function_schemas(entry)
        try:
            return json.dumps(funcs, ensure_ascii=False, indent=2)
        except Exception:
            return str(funcs)

    def build_prompt(self, entry):
        """Official BFCL system prompt (bfcl_eval/constants/default_prompts.py).

        A turn ends when the model returns an empty or non-decodable response.
        """
        functions_block = self._render_functions(entry)
        return (
            "You are an expert in composing functions. You are given a question and a set of possible functions. "
            "Based on the question, you will need to make one or more function/tool calls to achieve the purpose.\n"
            "If none of the functions can be used, point it out. "
            "If the given question lacks the parameters required by the function, also point it out.\n"
            "You should only return the function calls in your response.\n\n"
            "If you decide to invoke any of the function(s), you MUST put it in the format of "
            "[func_name1(params_name1=params_value1, params_name2=params_value2...), func_name2(params)]\n"
            "You SHOULD NOT include any other text in the response.\n\n"
            "At each turn, you should try your best to complete the tasks requested by the user within the current turn. "
            "Continue to output functions to call until you have fulfilled the user's request to the best of your ability. "
            "Once you have no more functions to call, the system will consider the current turn complete and proceed to the next turn or task.\n\n"
            "Here is a list of functions in JSON format that you can invoke.\n"
            f"{functions_block}\n"
        )

    def build_inputs(self, entry):
        user_turns = self._collect_user_messages(entry)
        return {
            "question": "\n".join(user_turns),
            "qid": entry.get("_qid", ""),
            "involved_classes": list(entry.get("involved_classes", [])),
            "turns": user_turns,
            "function_schemas": self._entry_function_schemas(entry),
        }

    def get_query(self, entry, inputs):
        turns = inputs.get("turns") or []
        # The first turn is the retrieval key.
        if turns:
            return str(turns[0])
        return str(inputs.get("question", ""))

    # Interactive episode

    # Optional explicit end-of-turn calls; the official prompt does not need them.
    _TURN_ADVANCE_NAMES = {"done_turn", "finish_turn", "end_turn", "next_turn", "advance_turn"}

    # Returned by _extract_actions when a response has no decodable call.
    _TURN_ADVANCE_SENTINEL = "__bfcl_advance_turn__"

    def _extract_actions(self, output):
        """Return the calls of one model response as a single batch.

        [] if there is no text (ends the episode), [sentinel] if nothing is decodable
        (ends the turn), else one string with one call per line.
        """
        text = str(output or "").strip()
        if not text:
            return []
        calls = parse_function_calls(text)
        if not calls:
            return [self._TURN_ADVANCE_SENTINEL]
        return ["\n".join(calls)]

    def _call_name(self, call_str):
        try:
            expr = ast.parse(str(call_str), mode="eval")
        except SyntaxError:
            return ""
        if not isinstance(expr.body, ast.Call):
            return ""
        fn = expr.body.func
        if isinstance(fn, ast.Attribute):
            return fn.attr
        if isinstance(fn, ast.Name):
            return fn.id
        return ""

    def _format_call_result(self, result):
        try:
            return json.dumps(result, ensure_ascii=False, default=str)[:1500]
        except Exception:
            return str(result)[:1500]

    def _format_batch_observation(self, results):
        """Render tool results as the next message shown to the model."""
        if not results:
            return "[no calls executed]"
        lines = []
        for item in results:
            tag = "tool" if item.get("ok") else "error"
            lines.append(f"[{tag}] {item['call']} -> {item['result']}")
        return "\n".join(lines)

    def _format_turn_prompt(self, turn_idx, is_start=False):
        state = self._episode_state
        turns = state["user_turns"]
        total = len(turns)
        if turn_idx >= total:
            return f"[All {total} turns completed.]"
        prefix = "" if is_start else "[Previous turn complete.]\n"
        return f"{prefix}[Turn {turn_idx + 1}/{total}] {turns[turn_idx]}"

    def start_episode(self, entry):
        involved = list(entry.get("involved_classes") or [])
        initial_config = entry.get("initial_config", {}) or {}
        backends = _instantiate_backends(involved, initial_config)
        user_turns = self._collect_user_messages(entry)
        self._episode_state = {
            "entry": dict(entry),
            "backends": backends,
            "involved": involved,
            "user_turns": user_turns,
            "turn_idx": 0,
            "steps_in_turn": 0,
            "total_steps": 0,
            "executed_actions": [],
            "parsed_actions": [],
            "model_errors": [],
            "trace": [],
            "done": False,
        }
        return self._format_turn_prompt(0, is_start=True)

    def _advance_turn(self, state, raw, kind):
        """Move to the next user turn."""
        turns = state["user_turns"]
        state["turn_idx"] += 1
        state["steps_in_turn"] = 0
        state["total_steps"] += 1
        if state["turn_idx"] >= len(turns):
            state["done"] = True
            obs = "[All turns completed.]"
        else:
            obs = self._format_turn_prompt(state["turn_idx"], is_start=False)
        state["trace"].append({
            "step": state["total_steps"],
            "turn_idx": state["turn_idx"] - 1,
            "action": raw,
            "kind": kind,
            "observation": obs,
        })
        if state["total_steps"] >= self.max_steps and not state["done"]:
            state["done"] = True
        return {
            "observation": obs,
            "done": bool(state["done"]),
            "won": False,
            "reward": "(0,)",
            "executed_action": "",
        }

    def step_episode(self, action, raw_action=None, meta=None):
        """Execute one model response: a batch of calls, or an end-of-turn sentinel."""
        state = self._episode_state
        if not isinstance(state, dict):
            raise RuntimeError("BFCL episode not started. Call start_episode(entry) first.")
        if state.get("done", False):
            return {
                "observation": "[episode ended]",
                "done": True,
                "won": bool(self._last_eval_info.get("state_match", False)
                           and self._last_eval_info.get("subset_match", False)),
                "reward": "(0,)",
                "executed_action": "",
            }

        raw_text = str(raw_action if raw_action is not None else action or "")
        state["parsed_actions"].append(raw_text)

        # No text at all: end the episode.
        if not str(action or "").strip():
            state["done"] = True
            state["total_steps"] += 1
            trace_item = {
                "step": state["total_steps"],
                "turn_idx": state["turn_idx"],
                "action": "",
                "kind": "empty",
                "observation": "[no action emitted - ending episode]",
            }
            state["trace"].append(trace_item)
            return {
                "observation": trace_item["observation"],
                "done": True,
                "won": False,
                "reward": "(0,)",
                "executed_action": "",
            }

        # No decodable call: next turn.
        if str(action).strip() == self._TURN_ADVANCE_SENTINEL:
            return self._advance_turn(state, raw=raw_text, kind="turn_advance_undecodable")

        # Nothing parseable: next turn.
        calls = parse_function_calls(str(action))
        if not calls:
            return self._advance_turn(state, raw=raw_text, kind="turn_advance_undecodable")

        # Explicit end-of-turn call: next turn.
        if any(self._call_name(c) in self._TURN_ADVANCE_NAMES for c in calls):
            return self._advance_turn(state, raw=raw_text, kind="turn_end_explicit")

        # Step limit of this turn reached: next turn.
        if state["steps_in_turn"] >= self.max_steps_per_turn:
            return self._advance_turn(state, raw=raw_text, kind="turn_forced")

        # Execute the calls in order, up to the step limits.
        results = []
        for call_str in calls:
            if state["total_steps"] >= self.max_steps:
                state["done"] = True
                break
            if state["steps_in_turn"] >= self.max_steps_per_turn:
                break
            ok, out = _exec_one_call(call_str, state["backends"])
            state["total_steps"] += 1
            state["steps_in_turn"] += 1
            if ok:
                state["executed_actions"].append(call_str)
                obs_text = self._format_call_result(out)
                # Many backends return {"error": ...} instead of raising.
                if isinstance(out, dict) and out.get("error"):
                    state["model_errors"].append({"call": call_str, "error": str(out.get("error"))})
            else:
                state["model_errors"].append({"call": call_str, "error": str(out)})
                obs_text = f"[exec_error] {out}"
            results.append({"call": call_str, "result": obs_text, "ok": ok})
            state["trace"].append({
                "step": state["total_steps"],
                "turn_idx": state["turn_idx"],
                "action": call_str,
                "kind": "call_ok" if ok else "call_err",
                "observation": obs_text,
            })

        obs = self._format_batch_observation(results)
        if state["total_steps"] >= self.max_steps:
            state["done"] = True
        return {
            "observation": obs,
            "done": bool(state["done"]),
            "won": False,
            "reward": "(0,)",
            "executed_action": "\n".join(r["call"] for r in results if r["ok"]),
        }

    def finish_episode(self):
        state = self._episode_state
        if not isinstance(state, dict):
            self._last_eval_info = {}
            return {
                "score": 0.0,
                "success": False,
                "steps_executed": 0,
                "executed_actions": [],
                "parsed_actions": [],
                "last_observation": "",
                "eval_trace": [],
            }
        entry = state["entry"]
        gt_calls = _flatten_ground_truth(entry)

        model_states = {
            cls: _serialize_state(inst) for cls, inst in state["backends"].items()
        }
        gt_states, gt_executed, gt_errors = self._replay(entry, gt_calls)
        state_ok = model_states == gt_states

        norm_model = [_normalize_call_string(c) for c in state["executed_actions"]]
        norm_gt = [_normalize_call_string(c) for c in gt_calls]
        subset_ok = _is_subsequence(norm_gt, norm_model)
        score = 1.0 if (state_ok and subset_ok) else 0.0

        last_obs = state["trace"][-1].get("observation", "") if state["trace"] else ""
        self._last_eval_info = {
            "steps_executed": len(state["executed_actions"]),
            "parsed_actions": list(state["parsed_actions"]),
            "executed_actions": list(state["executed_actions"]),
            "model_errors": list(state["model_errors"]),
            "gt_executed": list(gt_executed),
            "gt_errors": gt_errors,
            "state_match": bool(state_ok),
            "subset_match": bool(subset_ok),
            "turns_completed": int(state["turn_idx"]),
            "total_turns": len(state["user_turns"]),
            "last_observation": last_obs,
        }
        if self.debug_eval:
            self._last_eval_info["model_states"] = model_states
            self._last_eval_info["gt_states"] = gt_states
            self._last_eval_info["eval_trace"] = list(state["trace"])

        result = {
            "score": score,
            "success": bool(state_ok and subset_ok),
            "steps_executed": len(state["executed_actions"]),
            "executed_actions": list(state["executed_actions"]),
            "parsed_actions": list(state["parsed_actions"]),
            "state_match": bool(state_ok),
            "subset_match": bool(subset_ok),
            "last_observation": last_obs,
            "eval_trace": list(state["trace"]),
        }
        self._episode_state = None
        return result

    # Evaluation of single-response methods

    def _replay(self, entry, call_strings):
        """Run calls on fresh backends. Returns (final states, ok flags, errors)."""
        involved = list(entry.get("involved_classes", []))
        initial_config = entry.get("initial_config", {}) or {}
        backends = _instantiate_backends(involved, initial_config)
        executed = []
        errors = []
        for call in call_strings:
            ok, out = _exec_one_call(call, backends)
            if ok:
                executed.append(call)
            else:
                errors.append({"call": call, "error": str(out)})
        states = {cls: _serialize_state(inst) for cls, inst in backends.items()}
        return states, executed, errors

    def evaluate_entry(self, output, entry):
        model_calls = parse_function_calls(output)
        gt_calls = _flatten_ground_truth(entry)

        model_states, model_executed, model_errors = self._replay(entry, model_calls)
        gt_states, gt_executed, gt_errors = self._replay(entry, gt_calls)

        state_ok = model_states == gt_states

        norm_model = [_normalize_call_string(c) for c in model_executed]
        norm_gt = [_normalize_call_string(c) for c in gt_calls]
        subset_ok = _is_subsequence(norm_gt, norm_model)

        score = 1.0 if (state_ok and subset_ok) else 0.0

        self._last_eval_info = {
            "steps_executed": len(model_executed),
            "parsed_actions": list(model_calls),
            "executed_actions": list(model_executed),
            "model_errors": model_errors,
            "gt_executed": list(gt_executed),
            "gt_errors": gt_errors,
            "state_match": bool(state_ok),
            "subset_match": bool(subset_ok),
        }
        if self.debug_eval:
            self._last_eval_info["model_states"] = model_states
            self._last_eval_info["gt_states"] = gt_states
        return score

    def build_memory_record(self, entry, output, feedback, score):
        info = dict(self._last_eval_info or {})
        record = {
            "qid": entry.get("_qid", ""),
            "question": "\n".join(self._collect_user_messages(entry)),
            "involved_classes": list(entry.get("involved_classes", [])),
            "model_output": str(output),
            "feedback": feedback,
            "score": score,
            "parsed_actions": info.get("parsed_actions", []),
            "executed_actions": info.get("executed_actions", []),
            "steps_executed": info.get("steps_executed", 0),
            "state_match": info.get("state_match", False),
            "subset_match": info.get("subset_match", False),
            "turns_completed": info.get("turns_completed", 0),
            "total_turns": info.get("total_turns", 0),
        }
        if self.debug_eval:
            record["eval_debug"] = {
                "model_errors": info.get("model_errors", []),
                "gt_errors": info.get("gt_errors", []),
                "model_states": info.get("model_states", {}),
                "gt_states": info.get("gt_states", {}),
                "eval_trace": info.get("eval_trace", []),
            }
        return record

    def get_prompt(self):
        raise NotImplementedError("BFCL uses build_prompt(entry) in stream mode.")

    def get_inputs(self):
        raise NotImplementedError("BFCL uses build_inputs(entry) in stream mode.")

    def evaluate(self, output):
        raise NotImplementedError("BFCL uses evaluate_entry(output, entry).")
