"""Thin wrapper around the Gemini API.

Every call is timed, its token usage is turned into a US$ cost, and the record (with model and prompt
version) is kept in CALL_LOG (written to the llm_calls table by the pipeline), in RECENT and in the server log. This is where your latency and cost
numbers for the evaluation slides come from.
"""
import json
import random
import time
from dataclasses import dataclass, asdict, field
from typing import Optional

from . import config

CALL_LOG: list[dict] = []
_client = None

# Observability: every model call is also kept in RECENT (served at /api/observability/recent), written as one
# JSON line to the server log (visible in Render's log stream) and, if LLM_LOG_FILE is set, appended to that file.
# Each record carries the component, model, prompt version, latency, tokens, US$ cost and any error.
PROMPT_VERSIONS: dict[str, str] = {}
RECENT = __import__("collections").deque(maxlen=500)
_log = __import__("logging").getLogger("subtext.llm")


def _prompt_version(component: str) -> str:
    if component.startswith("extraction"):
        try:
            from .extraction.prompts import PROMPT_VERSION as pv
            return pv
        except Exception:
            return "n/a"
    if component == "embedding":
        return "embed-" + str(config.EMBED_DIM)
    keys = [k for k in PROMPT_VERSIONS if component.startswith(k)]
    return PROMPT_VERSIONS[max(keys, key=len)] if keys else "n/a"


def _record(rec) -> None:
    import os
    rec.prompt_version = _prompt_version(rec.component)
    row = asdict(rec)
    CALL_LOG.append(row)
    RECENT.append(row)
    line = json.dumps({"event": "llm_call", **row}, ensure_ascii=False)
    _log.info(line)
    print(line, flush=True)
    path = os.getenv("LLM_LOG_FILE", "")
    if path:
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def client():
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set. Put it in the .env file.")
        from google import genai
        from google.genai import types

        # Prevent Gemini requests from hanging indefinitely (milliseconds).
        _client = genai.Client(
            api_key=config.GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=45000),
        )
    return _client


@dataclass
class CallRecord:
    component: str
    model: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    ok: bool = True
    error: Optional[str] = None
    ts: float = field(default_factory=time.time)
    prompt_version: str = "n/a"


def _cost(inp: int, out: int) -> float:
    return inp / 1e6 * config.PRICE_INPUT_PER_M + out / 1e6 * config.PRICE_OUTPUT_PER_M


def generate_json(component: str, parts: list, schema=None, temperature: float = 0.0,
                  system: Optional[str] = None, retries: int = 0, model: Optional[str] = None,
                  seed: Optional[int] = None):
    """Call Gemini and return parsed JSON (dict). `parts` may mix strings and image bytes.

    Image parts are given as ("image", bytes, mime_type) tuples.
    """
    from google.genai import types

    model = model or config.GEMINI_MODEL
    contents = []
    for p in parts:
        if isinstance(p, tuple) and p[0] == "image":
            contents.append(types.Part.from_bytes(data=p[1], mime_type=p[2]))
        else:
            contents.append(p)

    cfg = dict(response_mime_type="application/json", temperature=temperature)
    if schema is not None:
        cfg["response_schema"] = schema
    if system:
        cfg["system_instruction"] = system
    if seed is not None:
        cfg["seed"] = seed
    if "2.5" in model:
        # Thinking tokens are billed as output; keep them off for these short structured tasks.
        cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

    last_err = None
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        try:
            resp = client().models.generate_content(
                model=model, contents=contents, config=types.GenerateContentConfig(**cfg))
            latency = (time.perf_counter() - t0) * 1000
            um = getattr(resp, "usage_metadata", None)
            inp = getattr(um, "prompt_token_count", 0) or 0
            out = (getattr(um, "candidates_token_count", 0) or 0) + (getattr(um, "thoughts_token_count", 0) or 0)
            data = json.loads(resp.text)
            _record(CallRecord(component, model, latency, inp, out, _cost(inp, out)))
            return data
        except Exception as e:  # network error, quota, invalid JSON ...
            latency = (time.perf_counter() - t0) * 1000
            last_err = e
            if "schema" in str(e).lower() and "response_schema" in cfg:
                cfg.pop("response_schema")  # SDK/model rejected the schema: fall back to plain JSON mode
            _record(CallRecord(component, model, latency, ok=False, error=str(e)[:300]))
            if attempt < retries:  # exponential backoff with jitter; 503 "overloaded" errors usually pass
                time.sleep(2 ** (attempt + 1) + random.random())
    raise RuntimeError(f"{component}: Gemini call failed after {retries + 1} attempts: {last_err}")


class EmbeddingQuotaError(RuntimeError):
    """Gemini refused embedding requests because the per-minute (or daily) quota is used up."""


import re as _re
import threading as _threading
from collections import deque as _deque

EMBED_CHUNK = 20                     # texts per API call
EMBED_PER_MINUTE = int(__import__("os").getenv("EMBED_PER_MINUTE", "80"))  # stay under the free-tier 100/min
EMBED_MAX_WAIT_S = 150               # give up after waiting this long in total
_embed_times = _deque()              # (timestamp, n_texts) sent in the last 60 s
_embed_lock = _threading.Lock()


def _retry_delay(err) -> float:
    m = _re.search(r"retry in ([\d.]+)\s*s", str(err), _re.I) or _re.search(r"retryDelay['\"]?:\s*['\"](\d+)s", str(err))
    return float(m.group(1)) if m else 30.0


def _is_quota(err) -> bool:
    s = str(err)
    return "429" in s or "RESOURCE_EXHAUSTED" in s


def _wait_for_room(n: int, deadline: float):
    """Block until sending n more texts keeps us under EMBED_PER_MINUTE in the last 60 seconds."""
    while True:
        with _embed_lock:
            now = time.time()
            while _embed_times and now - _embed_times[0][0] > 60:
                _embed_times.popleft()
            used = sum(c for _, c in _embed_times)
            if used + n <= EMBED_PER_MINUTE or not _embed_times:
                _embed_times.append((now, n))
                return
            wait = 60 - (now - _embed_times[0][0]) + 0.5
        if time.time() + wait > deadline:
            raise EmbeddingQuotaError("Gemini's embedding limit is busy. Nothing was saved. Wait about a minute "
                                      "and try again.")
        time.sleep(max(0.5, wait))


def embed(texts: list[str], task: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Embed texts with the Gemini embedding model (768 dimensions, unchanged).

    Sends small chunks, keeps under the per-minute quota, and when Google still answers 429 waits the time it
    suggests and retries. Raises EmbeddingQuotaError if the quota stays exhausted, so callers can report it
    clearly instead of crashing. Returns all embeddings or raises: never a partial list.
    """
    from google.genai import types

    out = []
    deadline = time.time() + EMBED_MAX_WAIT_S
    for i in range(0, len(texts), EMBED_CHUNK):
        batch = texts[i:i + EMBED_CHUNK]
        attempt = 0
        while True:
            _wait_for_room(len(batch), deadline)
            t0 = time.perf_counter()
            try:
                resp = client().models.embed_content(
                    model=config.EMBED_MODEL, contents=batch,
                    config=types.EmbedContentConfig(task_type=task, output_dimensionality=config.EMBED_DIM))
                break
            except Exception as e:
                _record(CallRecord("embedding", config.EMBED_MODEL, (time.perf_counter() - t0) * 1000,
                                                  ok=False, error=str(e)[:300]))
                if not _is_quota(e):
                    raise
                attempt += 1
                delay = min(_retry_delay(e) + 1, 60)
                if attempt > 3 or time.time() + delay > deadline:
                    raise EmbeddingQuotaError("Gemini's embedding limit has been reached (free tier: about 100 "
                                              "messages per minute). Nothing was saved. Wait about a minute and "
                                              "try again.") from e
                time.sleep(delay)
        latency = (time.perf_counter() - t0) * 1000
        approx_tokens = sum(len(t) for t in batch) // 4
        _record(CallRecord("embedding", config.EMBED_MODEL, latency, approx_tokens, 0,
                                          approx_tokens / 1e6 * config.PRICE_EMBED_PER_M))
        out.extend([list(e.values) for e in resp.embeddings])
    if len(out) != len(texts):
        raise RuntimeError(f"Embedding returned {len(out)} vectors for {len(texts)} texts.")
    return out


def drain_log() -> list[dict]:
    """Return and clear the calls made since the last drain (one request's worth)."""
    items = CALL_LOG[:]
    CALL_LOG.clear()
    return items
