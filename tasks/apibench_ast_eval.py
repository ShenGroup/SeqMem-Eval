"""APIBench AST evaluator, a port of Gorilla's `ast_eval_{hf,tf,th}.py` to Python's `ast`.

A prediction matches an API-pool entry if it calls the same function with every
required argument. It is correct if the matched entry also has the gold domain.
"""

from __future__ import annotations

import ast
from typing import Any, Dict, List, Optional, Tuple


Subset = str  # "hf" | "tf" | "th"


# Output extraction


def extract_candidate_api_call(output_text: str) -> str:
    """Extract the predicted api_call text from a model output, as Gorilla does."""
    if output_text is None:
        return ""
    text = str(output_text)
    parts = text.split("api_call")
    if len(parts) == 1:
        return text
    tail = parts[1].split("api_provider")[0]
    start = tail.index(":") if ":" in tail else 0
    end = tail.rindex(")") if ")" in tail else -2
    # Same slice as upstream.
    return tail[start + 2 : end + 1]


# AST helpers


def _dotted_func_name(call: ast.Call) -> str:
    """Return the dotted function name of a call, or "" on failure."""
    node: ast.AST = call.func
    parts: List[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    elif isinstance(node, ast.Call):
        # Chained call such as f()(): use the unparsed function.
        try:
            return ast.unparse(call.func)
        except Exception:
            return ""
    else:
        try:
            return ast.unparse(call.func)
        except Exception:
            return ""
    parts.reverse()
    return ".".join(parts)


def _all_calls(tree: ast.AST) -> List[ast.Call]:
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)]


def _required_args_for_reference(ref_call: ast.Call, subset: Subset) -> List[str]:
    """Return the required-argument snippets of a reference call.

    hf: positional args and keyword values.
    tf: positional args, the value of `model`, other keywords as key=value.
    th: only the values of `repo_or_dir` and `model`.
    """
    out: List[str] = []
    subset = subset.lower()
    if subset == "hf":
        for a in ref_call.args:
            try:
                out.append(ast.unparse(a))
            except Exception:
                continue
        for kw in ref_call.keywords:
            if kw.arg is None:
                continue
            try:
                out.append(ast.unparse(kw.value))
            except Exception:
                continue
    elif subset == "tf":
        for a in ref_call.args:
            try:
                out.append(ast.unparse(a))
            except Exception:
                continue
        for kw in ref_call.keywords:
            if kw.arg is None:
                continue
            try:
                if kw.arg == "model":
                    out.append(ast.unparse(kw.value))
                else:
                    out.append(f"{kw.arg}={ast.unparse(kw.value)}")
            except Exception:
                continue
    elif subset == "th":
        for kw in ref_call.keywords:
            if kw.arg in ("repo_or_dir", "model"):
                try:
                    out.append(ast.unparse(kw.value))
                except Exception:
                    continue
    else:
        raise ValueError(f"Unknown APIBench subset: {subset!r}")
    return out


def _strip_one_quote_layer(s: str) -> str:
    """Strip surrounding single quotes, as upstream does."""
    return s.lstrip("'").rstrip("'")


def _parse_single_call(call_text: str) -> Optional[ast.Call]:
    """Parse a reference api_call; return its first ast.Call or None."""
    try:
        module = ast.parse(call_text.strip())
    except SyntaxError:
        return None
    calls = _all_calls(module)
    return calls[0] if calls else None


# Matching


def _match_candidate_against_pool(
    candidate_calls: List[ast.Call],
    pool: List[Dict[str, Any]],
    subset: Subset,
) -> Optional[int]:
    """Return the index of the first matching pool entry, else None."""
    cand_texts: List[Tuple[str, str]] = []
    for c in candidate_calls:
        try:
            cand_texts.append((_dotted_func_name(c), ast.unparse(c)))
        except Exception:
            continue

    for idx, entry in enumerate(pool):
        ref_src = entry.get("api_call")
        if not isinstance(ref_src, str) or not ref_src.strip():
            continue
        ref_call = _parse_single_call(ref_src)
        if ref_call is None:
            continue
        ref_name = _dotted_func_name(ref_call)
        if not ref_name:
            continue
        required = _required_args_for_reference(ref_call, subset)
        if not required:
            # Upstream skips entries with empty required-args.
            continue
        chosen_text: Optional[str] = None
        for cand_name, cand_text in cand_texts:
            if cand_name == ref_name:
                chosen_text = cand_text
                break
        if chosen_text is None:
            continue
        ok = True
        for arg_text in required:
            needle = _strip_one_quote_layer(arg_text)
            if needle not in chosen_text:
                ok = False
                break
        if ok:
            return idx
    return None


# Public API


def evaluate_prediction(
    output_text: str,
    gold_api_data: Dict[str, Any],
    api_pool: List[Dict[str, Any]],
    subset: Subset,
) -> Dict[str, Any]:
    """Score one prediction.

    Returns `correct`, `hallucinated` (no pool entry matched), `matched_idx`,
    `predicted_call_text` and `reason` (correct, wrong_domain, no_pool_match,
    no_call or parse_error).
    """
    predicted_call_text = extract_candidate_api_call(output_text)
    info: Dict[str, Any] = {
        "correct": False,
        "hallucinated": False,
        "matched_idx": None,
        "predicted_call_text": predicted_call_text,
        "reason": "",
    }

    try:
        tree = ast.parse(predicted_call_text)
    except SyntaxError:
        info["hallucinated"] = True
        info["reason"] = "parse_error"
        return info

    calls = _all_calls(tree)
    if not calls:
        info["hallucinated"] = True
        info["reason"] = "no_call"
        return info

    matched_idx = _match_candidate_against_pool(calls, api_pool, subset)
    if matched_idx is None:
        info["hallucinated"] = True
        info["reason"] = "no_pool_match"
        return info

    info["matched_idx"] = int(matched_idx)
    ref_domain = api_pool[matched_idx].get("domain")
    gold_domain = (gold_api_data or {}).get("domain")
    if ref_domain == gold_domain:
        info["correct"] = True
        info["reason"] = "correct"
    else:
        info["correct"] = False
        info["reason"] = "wrong_domain"
    return info
