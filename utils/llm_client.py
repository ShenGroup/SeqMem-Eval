from __future__ import annotations

import os
import random
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

# Reasoning text and token counts of the latest generate() call on this thread.
_LAST_CALL: "threading.local" = threading.local()


def _reset_last_call() -> None:
    _LAST_CALL.reasoning_content = ""
    _LAST_CALL.reasoning_tokens = None
    _LAST_CALL.completion_tokens = None


def _accumulate(reasoning_tokens, completion_tokens) -> None:
    cur_r = getattr(_LAST_CALL, "reasoning_tokens_total", 0) or 0
    cur_c = getattr(_LAST_CALL, "completion_tokens_total", 0) or 0
    if reasoning_tokens:
        cur_r += int(reasoning_tokens)
    if completion_tokens:
        cur_c += int(completion_tokens)
    _LAST_CALL.reasoning_tokens_total = cur_r
    _LAST_CALL.completion_tokens_total = cur_c


def get_last_call_reasoning() -> Dict[str, Optional[object]]:
    """Return the reasoning text and token counts of the latest call on this thread."""
    return {
        "reasoning_content": getattr(_LAST_CALL, "reasoning_content", "") or "",
        "reasoning_tokens":  getattr(_LAST_CALL, "reasoning_tokens",  None),
        "completion_tokens": getattr(_LAST_CALL, "completion_tokens", None),
    }


def reset_call_accumulators() -> None:
    """Reset the per-sample token totals."""
    _LAST_CALL.reasoning_tokens_total = 0
    _LAST_CALL.completion_tokens_total = 0


def get_call_totals() -> Dict[str, int]:
    return {
        "reasoning_tokens_total":  getattr(_LAST_CALL, "reasoning_tokens_total", 0) or 0,
        "completion_tokens_total": getattr(_LAST_CALL, "completion_tokens_total", 0) or 0,
    }

# Keep transformers on the PyTorch path.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")


def _load_dotenv_once() -> None:
    """Load a repo-root .env file; variables that are already set win."""
    repo_root = Path(__file__).resolve().parent.parent
    env_path = repo_root / ".env"
    if not env_path.is_file():
        return
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if (value.startswith('"') and value.endswith('"')) or (
                value.startswith("'") and value.endswith("'")
            ):
                value = value[1:-1]
            os.environ.setdefault(key, value)
    except OSError:
        pass


_load_dotenv_once()

try:
    from openai import OpenAI

    _HAS_OPENAI = True
except Exception:
    _HAS_OPENAI = False

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _HAS_TRANSFORMERS = True
except Exception:
    _HAS_TRANSFORMERS = False

try:
    from vllm import LLM, SamplingParams

    _HAS_VLLM = True
except Exception:
    _HAS_VLLM = False


_CACHE: Dict[str, Tuple[object, object]] = {}
_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", "./model_cache")


def _resolve_provider(model_name: str) -> str:
    model_key = model_name.strip().lower()
    if model_key.startswith("openrouter/") or model_key == "openrouter":
        return "openrouter"
    for name in _COMPAT_PROVIDERS:
        if model_key.startswith(f"{name}/"):
            return name
    if model_key.startswith("openai/") or model_key in {"openai", "chatgpt"}:
        return "openai"
    return "local"


def _resolve_openrouter_model(model_name: str) -> str:
    model_key = model_name.strip()
    if model_key.lower().startswith("openrouter/"):
        remainder = model_key.split("/", 1)[1]
        if not remainder:
            raise RuntimeError(
                "OpenRouter model name must include a provider/model suffix, "
                "e.g. openrouter/openai/gpt-5.2"
            )
        return remainder
    if model_key.lower() == "openrouter":
        default = os.getenv("OPENROUTER_MODEL")
        if not default:
            raise RuntimeError(
                "OPENROUTER_MODEL is not set. Either pass "
                "--generation-model openrouter/<provider>/<model> "
                "or export OPENROUTER_MODEL=<provider>/<model>."
            )
        return default
    return model_key


def _generate_openrouter(
    model_name: str,
    prompt: str,
    temperature: float,
    max_new_tokens: int,
) -> str:
    if not _HAS_OPENAI:
        raise RuntimeError("openai SDK not installed. Please install: pip install openai")
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Add it to .env or export it in your shell."
        )

    base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    # Disable SDK retries (handled below) and cap each request's wall time.
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        max_retries=0,
        timeout=float(os.getenv("OPENROUTER_REQUEST_TIMEOUT", "180")),
    )
    or_model = _resolve_openrouter_model(model_name)

    extra_headers: Dict[str, str] = {}
    referer = os.getenv("OPENROUTER_SITE_URL")
    title = os.getenv("OPENROUTER_SITE_NAME")
    if referer:
        extra_headers["HTTP-Referer"] = referer
    if title:
        extra_headers["X-OpenRouter-Title"] = title

    extra_body: Dict[str, object] = {}
    provider_env = os.getenv("OPENROUTER_PROVIDER", "").strip()
    if provider_env:
        providers = [p.strip() for p in provider_env.split(",") if p.strip()]
        if providers:
            extra_body["provider"] = {
                "only": providers,
                "allow_fallbacks": False,
            }

    reasoning_env = os.getenv("OPENROUTER_REASONING", "").strip().lower()
    if reasoning_env in {"off", "disable", "disabled", "false", "0", "no"}:
        extra_body["reasoning"] = {"effort": "none"}
    elif reasoning_env in {"on", "enable", "enabled", "true", "1", "yes"}:
        extra_body["reasoning"] = {"enabled": True}
    elif reasoning_env in {"low", "medium", "high"}:
        # Reasoning-only models can only be tuned through the effort level.
        extra_body["reasoning"] = {"effort": reasoning_env}

    # Chat-template switch for thinking mode (e.g. Qwen3.5).
    enable_thinking_env = os.getenv("OPENROUTER_ENABLE_THINKING", "").strip().lower()
    if enable_thinking_env in {"off", "false", "0", "no", "disable", "disabled"}:
        extra_body.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
    elif enable_thinking_env in {"on", "true", "1", "yes", "enable", "enabled"}:
        extra_body.setdefault("chat_template_kwargs", {})["enable_thinking"] = True

    # Sampling parameters; those unknown to the OpenAI SDK go through extra_body.
    sampling_kwargs: Dict[str, float] = {}

    def _env_float(name: str):
        raw = os.getenv(name, "").strip()
        if raw == "":
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    for name, key in (
        ("OPENROUTER_TOP_P", "top_p"),
        ("OPENROUTER_PRESENCE_PENALTY", "presence_penalty"),
        ("OPENROUTER_FREQUENCY_PENALTY", "frequency_penalty"),
    ):
        val = _env_float(name)
        if val is not None:
            sampling_kwargs[key] = val

    for name, key in (
        ("OPENROUTER_TOP_K", "top_k"),
        ("OPENROUTER_MIN_P", "min_p"),
        ("OPENROUTER_REPETITION_PENALTY", "repetition_penalty"),
    ):
        val = _env_float(name)
        if val is not None:
            extra_body[key] = val

    # Retry transient connection errors with exponential backoff.
    max_retries = int(os.getenv("OPENROUTER_MAX_RETRIES", "15"))
    retry_delay = 2
    for attempt in range(max_retries):
        try:
            messages = [{"role": "user", "content": prompt}]
            prefill = os.getenv("OPENROUTER_ASSISTANT_PREFILL", "")
            if prefill:
                # Decode literal \n so that plain env values work.
                prefill = prefill.encode("utf-8").decode("unicode_escape")
                messages.append({"role": "assistant", "content": prefill})
            kwargs = {
                "model": or_model,
                "messages": messages,
                "max_tokens": max_new_tokens,
                "temperature": float(temperature),
            }
            kwargs.update(sampling_kwargs)
            if extra_headers:
                kwargs["extra_headers"] = extra_headers
            if extra_body:
                kwargs["extra_body"] = extra_body
            resp = client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content if resp.choices else ""
            # Keep reasoning text and token counts for the runner.
            try:
                msg = resp.choices[0].message if resp.choices else None
                reasoning = getattr(msg, "reasoning", None) if msg is not None else None
                if reasoning is None and msg is not None and hasattr(msg, "model_extra"):
                    reasoning = (msg.model_extra or {}).get("reasoning")
                _LAST_CALL.reasoning_content = (reasoning or "")
            except Exception:
                _LAST_CALL.reasoning_content = ""
            try:
                usage = getattr(resp, "usage", None)
                ctd = getattr(usage, "completion_tokens_details", None) if usage else None
                if ctd is None and usage is not None and hasattr(usage, "model_extra"):
                    ctd_d = (usage.model_extra or {}).get("completion_tokens_details") or {}
                    rt = ctd_d.get("reasoning_tokens") if isinstance(ctd_d, dict) else None
                else:
                    rt = getattr(ctd, "reasoning_tokens", None) if ctd is not None else None
                ct = getattr(usage, "completion_tokens", None) if usage else None
                _LAST_CALL.reasoning_tokens = rt
                _LAST_CALL.completion_tokens = ct
                _accumulate(rt, ct)
            except Exception:
                _LAST_CALL.reasoning_tokens = None
                _LAST_CALL.completion_tokens = None
            return (content or "").strip()
        except Exception as exc:
            if attempt < max_retries - 1:
                print(f"OpenRouter error (try {attempt + 1}/{max_retries}): {exc}")
                print(f"Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
                retry_delay *= 2
            else:
                raise RuntimeError(
                    f"OpenRouter request failed after retries: {exc}"
                ) from exc

    return ""


# OpenAI-compatible providers. Env vars: <PREFIX>_API_KEY, <PREFIX>_BASE_URL,
# <PREFIX>_REQUEST_TIMEOUT, <PREFIX>_MAX_RETRIES, <PREFIX>_MAX_RATE_LIMIT_WAITS.
_COMPAT_PROVIDERS: Dict[str, Tuple[str, str, str]] = {
    # name: (env prefix, default base URL, display name)
    "siliconflow": ("SILICONFLOW", "https://api.siliconflow.cn/v1", "SiliconFlow"),
    # Mainland China: https://dashscope.aliyuncs.com/compatible-mode/v1
    "dashscope": ("DASHSCOPE", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "DashScope"),
    # Local `vllm serve`; start it with --reasoning-parser qwen3 for Qwen3 models.
    "vllm": ("VLLM", "http://127.0.0.1:8100/v1", "vLLM"),
}


def _generate_openai_compatible(
    provider: str,
    model_name: str,
    prompt: str,
    temperature: float,
    max_new_tokens: int,
) -> str:
    """Call an OpenAI-compatible endpoint, e.g. vllm/Qwen/Qwen3-8B.

    OPENROUTER_REASONING and the OPENROUTER_* sampling variables apply here too.
    """
    if not _HAS_OPENAI:
        raise RuntimeError("openai SDK not installed. Please install: pip install openai")
    prefix, default_base, display = _COMPAT_PROVIDERS[provider]
    # A local vLLM server needs no key, but the SDK requires a non-empty string.
    api_key = os.getenv(f"{prefix}_API_KEY") or ("EMPTY" if provider == "vllm" else None)
    if not api_key:
        raise RuntimeError(
            f"{prefix}_API_KEY is not set. Add it to .env or export it in your shell."
        )
    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv(f"{prefix}_BASE_URL", default_base),
        max_retries=0,
        timeout=float(os.getenv(f"{prefix}_REQUEST_TIMEOUT", "300")),
    )
    api_model = model_name.strip().split("/", 1)[1]

    extra_body: Dict[str, object] = {}
    reasoning_env = os.getenv("OPENROUTER_REASONING", "").strip().lower()
    thinking = None
    if reasoning_env in {"off", "disable", "disabled", "false", "0", "no"}:
        thinking = False
    elif reasoning_env in {"on", "enable", "enabled", "true", "1", "yes", "low", "medium", "high"}:
        thinking = True
    if thinking is not None:
        if provider == "vllm":  # vLLM reads the switch from the chat template
            extra_body["chat_template_kwargs"] = {"enable_thinking": thinking}
        else:
            extra_body["enable_thinking"] = thinking

    kwargs: Dict[str, object] = {
        "model": api_model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_new_tokens,
        "temperature": float(temperature),
    }
    for name, key in (
        ("OPENROUTER_TOP_P", "top_p"),
        ("OPENROUTER_PRESENCE_PENALTY", "presence_penalty"),
        ("OPENROUTER_FREQUENCY_PENALTY", "frequency_penalty"),
        ("OPENROUTER_TOP_K", "top_k"),
        ("OPENROUTER_MIN_P", "min_p"),
    ):
        raw = os.getenv(name, "").strip()
        if raw:
            target = kwargs if key in {"top_p", "presence_penalty", "frequency_penalty"} else extra_body
            # SiliconFlow rejects a float top_k.
            target[key] = int(float(raw)) if key == "top_k" else float(raw)
    # Optional fixed sampling seed; leave unset for random sampling.
    seed_env = os.getenv("SAMPLING_SEED", "").strip()
    if seed_env:
        kwargs["seed"] = int(seed_env)
    if extra_body:
        kwargs["extra_body"] = extra_body
    # DashScope serves Qwen3 thinking mode only as a stream.
    stream = provider == "dashscope" and extra_body.get("enable_thinking") is True
    if stream:
        kwargs["stream"] = True
        kwargs["stream_options"] = {"include_usage": True}

    max_retries = int(os.getenv(f"{prefix}_MAX_RETRIES", "10"))
    # On 429, wait with a long jittered pause: rejected requests still count
    # toward the rate limit.
    max_rate_limit_waits = int(os.getenv(f"{prefix}_MAX_RATE_LIMIT_WAITS", "40"))
    retry_delay = 2.0
    errors = rate_limit_waits = 0
    while True:
        try:
            resp = client.chat.completions.create(**kwargs)
            if stream:
                content_parts, reasoning_parts, usage = [], [], None
                for chunk in resp:
                    if getattr(chunk, "usage", None):
                        usage = chunk.usage
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if getattr(delta, "content", None):
                        content_parts.append(delta.content)
                    dx = getattr(delta, "model_extra", None) or {}
                    rc = dx.get("reasoning_content") or dx.get("reasoning")
                    if rc:
                        reasoning_parts.append(rc)
                content = "".join(content_parts)
                reasoning = "".join(reasoning_parts)
            else:
                msg = resp.choices[0].message if resp.choices else None
                content = (msg.content if msg is not None else "") or ""
                extra = (getattr(msg, "model_extra", None) or {}) if msg is not None else {}
                reasoning = extra.get("reasoning_content") or extra.get("reasoning") or ""
                usage = getattr(resp, "usage", None)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            # Client errors do not resolve on retry.
            if status in {400, 401, 403, 404}:
                raise RuntimeError(f"{display} request failed: {exc}") from exc
            if status == 429:
                rate_limit_waits += 1
                if rate_limit_waits > max_rate_limit_waits:
                    raise RuntimeError(f"{display} still rate-limited: {exc}") from exc
                time.sleep(20.0 + 20.0 * random.random())
                continue
            errors += 1
            if errors >= max_retries:
                raise RuntimeError(f"{display} request failed: {exc}") from exc
            print(f"{display} error (try {errors}/{max_retries}): {exc}")
            time.sleep(retry_delay)
            retry_delay = min(retry_delay * 2, 60.0)
            continue
        _LAST_CALL.reasoning_content = reasoning
        ctd = getattr(usage, "completion_tokens_details", None) if usage else None
        rt = getattr(ctd, "reasoning_tokens", None) if ctd is not None else None
        ct = getattr(usage, "completion_tokens", None) if usage else None
        _LAST_CALL.reasoning_tokens = rt
        _LAST_CALL.completion_tokens = ct
        _accumulate(rt, ct)
        return content.strip()


def _resolve_local_backend() -> str:
    backend = os.getenv("LLM_BACKEND", "transformers").strip().lower()
    if backend not in {"auto", "vllm", "transformers"}:
        raise RuntimeError(
            "Invalid LLM_BACKEND. Expected one of: auto, vllm, transformers"
        )
    return backend


def _resolve_openai_model(model_name: str) -> str:
    model_key = model_name.strip()
    if model_key.lower().startswith("openai/"):
        return model_key.split("/", 1)[1]
    if model_key.lower() in {"openai", "chatgpt"}:
        return os.getenv("OPENAI_MODEL", "gpt-5.2")
    return model_key


def _generate_openai(
    model_name: str,
    prompt: str,
    max_new_tokens: int,
) -> str:
    if not _HAS_OPENAI:
        raise RuntimeError("openai not installed. Please install: pip install openai")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    client = OpenAI(api_key=api_key)
    openai_model = _resolve_openai_model(model_name)

    max_retries = 5
    retry_delay = 2
    for attempt in range(max_retries):
        try:
            resp = client.responses.create(
                model=openai_model,
                input=prompt,
                max_output_tokens=max_new_tokens,
                reasoning={"effort": "none"},
            )
            return (resp.output_text or "").strip()
        except Exception as exc:
            if attempt < max_retries - 1:
                print(f"OpenAI error (try {attempt + 1}/{max_retries}): {exc}")
                print(f"Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
                retry_delay *= 2
            else:
                raise RuntimeError(f"OpenAI request failed after retries: {exc}") from exc

    return ""


def _load_local_model_with_vllm(model_name: str):
    key = f"{model_name}|vllm"
    tok, llm = _CACHE.get(key, (None, None))
    if tok is not None and llm is not None:
        return tok, llm

    tok = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        cache_dir=_CACHE_DIR,
    )
    if tok.pad_token_id is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    llm_kwargs = {
        "model": model_name,
        "tensor_parallel_size": 2,
        "gpu_memory_utilization": 0.9,
    }
    # By default vLLM derives max_model_len from the model config.
    user_max_model_len = os.getenv("VLLM_MAX_MODEL_LEN")
    if user_max_model_len:
        llm_kwargs["max_model_len"] = int(user_max_model_len)

    llm = LLM(**llm_kwargs)
    _CACHE[key] = (tok, llm)
    return tok, llm


def _generate_local_with_vllm(
    model_name: str,
    prompt: str,
    temperature: float,
    max_new_tokens: int,
) -> str:
    tok, llm = _load_local_model_with_vllm(model_name)

    if hasattr(tok, "apply_chat_template"):
        chat_text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        chat_text = prompt

    sampling_params = SamplingParams(
        max_tokens=max_new_tokens,
        temperature=float(temperature),
        n=1,
        stop_token_ids=[tok.eos_token_id] if tok.eos_token_id is not None else None,
    )
    outputs = llm.generate([chat_text], sampling_params, use_tqdm=False)
    return outputs[0].outputs[0].text.strip()


def _load_local_model_with_transformers(model_name: str):
    key = f"{model_name}|hf"
    tok, mdl = _CACHE.get(key, (None, None))
    if tok is not None and mdl is not None:
        return tok, mdl

    tok = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        cache_dir=_CACHE_DIR,
    )
    mdl = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        cache_dir=_CACHE_DIR,
    )
    mdl.eval()
    _CACHE[key] = (tok, mdl)
    return tok, mdl


def _generate_local_with_transformers(
    model_name: str,
    prompt: str,
    temperature: float,
    max_new_tokens: int,
) -> str:
    tok, mdl = _load_local_model_with_transformers(model_name)

    if tok.pad_token_id is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    if hasattr(tok, "apply_chat_template"):
        chat_text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        chat_text = prompt

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mdl.to(device)
    inputs = tok(chat_text, return_tensors="pt").to(device)
    out_ids = mdl.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=(temperature > 0),
        temperature=float(temperature),
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    new_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()


def generate(
    model_name: str,
    prompt: str,
    temperature: float = 0.0,
    max_new_tokens: int = 256,
) -> str:
    _reset_last_call()
    provider = _resolve_provider(model_name)
    if provider == "openai":
        return _generate_openai(model_name, prompt, max_new_tokens)
    if provider == "openrouter":
        return _generate_openrouter(model_name, prompt, temperature, max_new_tokens)
    if provider in _COMPAT_PROVIDERS:
        return _generate_openai_compatible(provider, model_name, prompt, temperature, max_new_tokens)

    if not _HAS_TRANSFORMERS:
        raise RuntimeError(
            "Local generation requires transformers and torch. "
            "Please install: pip install transformers torch"
        )

    backend = _resolve_local_backend()

    if backend == "vllm":
        if not _HAS_VLLM:
            raise RuntimeError(
                "LLM_BACKEND=vllm is set, but vllm is not available. "
                "Please install: pip install vllm"
            )
        return _generate_local_with_vllm(model_name, prompt, temperature, max_new_tokens)

    if backend == "transformers":
        return _generate_local_with_transformers(model_name, prompt, temperature, max_new_tokens)

    # auto: try vLLM first, then fall back to transformers.
    if _HAS_VLLM:
        try:
            return _generate_local_with_vllm(
                model_name,
                prompt,
                temperature,
                max_new_tokens,
            )
        except Exception as exc:
            print(f"vLLM failed, fallback to transformers: {exc}")

    return _generate_local_with_transformers(
        model_name,
        prompt,
        temperature,
        max_new_tokens,
    )
