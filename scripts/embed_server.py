"""Shared embedding server, so that parallel workers do not each load the model.

Example:
    python scripts/embed_server.py --port 9001 --device cuda:0
    export EMBED_BACKEND=remote_http EMBED_SERVER_URL=http://127.0.0.1:9001
"""
import argparse
import logging
import os
from typing import List

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer


logging.basicConfig(level=logging.INFO, format="[embed_server] %(asctime)s %(message)s")
log = logging.getLogger(__name__)


class EmbedRequest(BaseModel):
    texts: List[str]
    normalize: bool = True


def build_app(model_name: str, device: str, max_batch: int = 64) -> FastAPI:
    import asyncio

    import torch

    log.info(f"Loading {model_name} on {device}")
    os.environ.setdefault("HF_HOME", os.environ.get("MODEL_CACHE_DIR", "./model_cache"))
    model = SentenceTransformer(model_name, device=device)
    log.info("Ready")

    app = FastAPI()
    # One encode() at a time, to keep GPU memory bounded.
    encode_lock = asyncio.Lock()
    # LRU cache keyed by (normalize, text), so each distinct text is encoded once.
    from collections import OrderedDict

    cache: "OrderedDict[tuple, list]" = OrderedDict()
    cache_max = int(os.environ.get("EMBED_CACHE_MAX", "400000"))
    stats = {"served": 0, "encoded": 0}

    @app.get("/health")
    def health():
        return {"ok": True, "model": model_name, "device": device,
                "cache_size": len(cache), **stats}

    @app.post("/embed")
    async def embed(req: EmbedRequest):
        if not req.texts:
            return {"embeddings": []}
        keys = [(req.normalize, t) for t in req.texts]
        if any(k not in cache for k in keys):
            async with encode_lock:
                # Re-check under the lock: other requests may have filled the cache.
                missing = list(dict.fromkeys(k[1] for k in keys if k not in cache))
                stats["encoded"] += len(missing)
                for i in range(0, len(missing), max_batch):
                    batch = missing[i : i + max_batch]
                    with torch.inference_mode():
                        vectors = model.encode(
                            batch,
                            normalize_embeddings=req.normalize,
                            show_progress_bar=False,
                            convert_to_numpy=True,
                        )
                    for text, vec in zip(batch, vectors):
                        cache[(req.normalize, text)] = vec.tolist()
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
        stats["served"] += len(keys)
        out = []
        for k in keys:
            cache.move_to_end(k)
            out.append(cache[k])
        while len(cache) > cache_max:
            cache.popitem(last=False)
        return {"embeddings": out}

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9001)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-batch", type=int, default=64,
                    help="Chunk incoming /embed payloads into this many texts per encode call.")
    args = ap.parse_args()

    app = build_app(args.model, args.device, max_batch=args.max_batch)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
