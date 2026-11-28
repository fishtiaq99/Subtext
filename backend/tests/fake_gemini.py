"""A fake Gemini for offline tests: patches app.llm so no API key or network is needed."""
import hashlib
import re

from app import llm


def _embed(texts, task="RETRIEVAL_DOCUMENT"):
    out = []
    for t in texts:
        h = hashlib.sha256(t.lower().encode()).digest()
        v = [((h[i % 32] / 255.0) - 0.5) for i in range(16)]
        for w in re.findall(r"\w+", t.lower()):  # crude bag of words so similar texts are close
            v[sum(map(ord, w)) % 16] += 1.0
        out.append(v)
    return out


def _numbered(prompt):
    return len(re.findall(r"^\d+\. ", prompt.split("Messages:")[-1], re.M))


def _generate_json(component, parts, schema=None, **kw):
    llm.CALL_LOG.append(dict(component=component, model="fake", latency_ms=5.0, input_tokens=100,
                             output_tokens=50, cost_usd=0.0001, ok=True, error=None, ts=0))
    prompt = " ".join(p for p in parts if isinstance(p, str))
    if component.startswith("extraction"):
        return {"app": "whatsapp", "contact_name": None,
                "messages": [{"sender": "left", "text": "Assignment ka kya scene hai?", "time": "21:05", "partial": False},
                             {"sender": "right", "text": "Main kal tak bhej dungi", "time": "21:12", "partial": False},
                             {"sender": "left", "text": "ok", "time": "21:13", "partial": False}]}
    if component.startswith("tone"):
        n = _numbered(prompt)
        return {"labels": [{"index": i, "tone": "neutral", "confidence": 0.9 if i % 2 == 0 else 0.4} for i in range(n)]}
    if component.startswith("commitments"):
        n = _numbered(prompt)
        items = []
        for i in range(n):
            kind = "commitment" if i == 1 else "none"
            items.append({"index": i, "kind": kind, "owner": "me", "action": "send the assignment",
                          "due_text": "kal" if kind == "commitment" else None, "confidence": 0.8})
        return {"items": items}
    if component == "replies":
        return {"replies": [{"approach": a, "text": f"{a} reply yaar"} for a in ("short yes", "ask back", "offer time")]}
    if component == "refine":
        return {"text": "shorter reply"}
    if component == "judge":
        return {"winner": "A", "relevance": 4, "consistency": 5, "appropriateness": 4, "followed": True, "meaning": 4}
    return {}


def install():
    llm.generate_json = _generate_json
    llm.embed = _embed
