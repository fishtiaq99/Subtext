"""Free-tier helpers for the evaluation scripts (the app itself is not changed).

install() patches app.llm, only inside the evaluation process, so that:
  * every Gemini call (generation and embedding) is cached on disk in results/cache/ - re-running or resuming a
    script never repeats a call that already succeeded;
  * generation calls are paced (GEN_PER_MINUTE, default 8) to stay under the free-tier per-minute limit;
  * a per-minute 429 waits the suggested time and retries (up to 3 times);
  * a DAILY quota error raises QuotaStop, so scripts save what they have and exit cleanly. Run the same command
    again after the quota resets and it continues where it stopped.
"""
import hashlib
import json
import os
import re
import time

from common import RESULTS

from app import llm

CACHE_DIR = RESULTS / "cache"
GEN_PER_MINUTE = int(os.getenv("GEN_PER_MINUTE", "8"))
STATS = {"cached": 0, "api": 0}


class QuotaStop(RuntimeError):
    """The daily free-tier quota is used up. Progress so far is saved; re-run later to continue."""


def _key(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, (bytes, bytearray)):
            h.update(bytes(p))
        else:
            h.update(json.dumps(p, sort_keys=True, ensure_ascii=False, default=str).encode())
        h.update(b"\x1f")
    return h.hexdigest()


class _Store:
    def __init__(self, name):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.path = CACHE_DIR / f"{name}.jsonl"
        self.data = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    self.data[row["k"]] = row["v"]
                except Exception:
                    pass  # a half-written last line after a crash is ignored

    def get(self, k):
        return self.data.get(k)

    def put(self, k, v):
        self.data[k] = v
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"k": k, "v": v}, ensure_ascii=False) + "\n")


def _is_daily(err) -> bool:
    s = str(err)
    return ("PerDay" in s or "per day" in s.lower()) and ("429" in s or "RESOURCE_EXHAUSTED" in s)


def _is_rate(err) -> bool:
    s = str(err)
    return "429" in s or "RESOURCE_EXHAUSTED" in s or "quota" in s.lower()


def _delay(err) -> float:
    m = re.search(r"retry in ([\d.]+)\s*s", str(err), re.I) or re.search(r"retryDelay['\"]?:\s*['\"](\d+)s", str(err))
    return float(m.group(1)) if m else 30.0


_installed = False


def install():
    global _installed
    if _installed:
        return
    _installed = True
    gen_store, emb_store = _Store("generate"), _Store("embed")
    real_gen, real_emb = llm.generate_json, llm.embed
    sent = []  # timestamps of generation calls in the last minute

    def pace():
        while True:
            now = time.time()
            while sent and now - sent[0] > 60:
                sent.pop(0)
            if len(sent) < GEN_PER_MINUTE:
                sent.append(now)
                return
            time.sleep(60 - (now - sent[0]) + 0.3)

    def generate_json(component, parts, schema=None, temperature=0.0, system=None, retries=0, model=None, seed=None):
        enc = [("image", _key(p[1]), p[2]) if isinstance(p, tuple) else p for p in parts]
        k = _key("gen", model or llm.config.GEMINI_MODEL, enc, getattr(schema, "__name__", None), temperature, system, seed)
        hit = gen_store.get(k)
        if hit is not None:
            STATS["cached"] += 1
            return hit
        for attempt in range(4):
            pace()
            try:
                out = real_gen(component, parts, schema=schema, temperature=temperature, system=system,
                               retries=0, model=model, seed=seed)
                gen_store.put(k, out)
                STATS["api"] += 1
                return out
            except Exception as e:
                if _is_daily(e):
                    raise QuotaStop(str(e)[:300])
                if _is_rate(e) and attempt < 3:
                    time.sleep(min(_delay(e) + 1, 65))
                    continue
                if ("503" in str(e) or "UNAVAILABLE" in str(e) or "504" in str(e)) and attempt < 3:
                    time.sleep(10 * (attempt + 1))
                    continue
                raise

    def embed(texts, task="RETRIEVAL_DOCUMENT"):
        keys = [_key("emb", llm.config.EMBED_MODEL, llm.config.EMBED_DIM, task, t) for t in texts]
        todo = [(k, t) for k, t in zip(keys, texts) if emb_store.get(k) is None]
        if todo:
            try:
                vecs = real_emb([t for _, t in todo], task=task)
            except Exception as e:
                if _is_daily(e) or "per day" in str(e).lower() or "embedding limit" in str(e):
                    raise QuotaStop(str(e)[:300])
                raise
            for (k, _), v in zip(todo, vecs):
                emb_store.put(k, v)
            STATS["api"] += len(todo)
        STATS["cached"] += len(texts) - len(todo)
        return [emb_store.get(k) for k in keys]

    llm.generate_json = generate_json
    llm.embed = embed


def summary() -> str:
    return f"Gemini calls this run: {STATS['api']} new, {STATS['cached']} answered from cache."
