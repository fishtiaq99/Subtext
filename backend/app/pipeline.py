"""The product pipeline behind the web API.

screenshots -> blur -> extract each (with fallback) -> merge overlaps -> quality flags ┐
pasted text / WhatsApp export -> deterministic parser ──────────────────────────────────┴-> tone in context
   -> commitments -> statistics with reliability flags -> store
conversation + goal -> style profile + retrieved past messages -> 3 replies -> (refine) -> copy
"""
import time
import uuid
from datetime import date, datetime, timedelta, timezone

from . import analytics, commitments, config, llm, reconstruct, replies, textinput, tone
from .db import get_db
from .extraction import extract
from .extraction.prompts import PROMPT_VERSION
from .preprocess import anonymise
from .schemas import Conversation


def _title(conv: Conversation) -> str:
    first = next((m.text for m in conv.messages if m.text), "") or "Conversation"
    name = conv.contact_name or "chat"
    return f"{name}: {first[:40]}"


def _finish(uid, conv: Conversation, source, method, request_id, t0, extra=None) -> dict:
    db = get_db()
    conv = reconstruct.annotate(conv)
    tone_error = None
    try:
        conv = tone.label_conversation(conv, "few_shot_context")
    except Exception as e:  # tone failing must not lose the transcript
        tone_error = str(e)[:200]
    stats = analytics.compute(conv)
    cid = db.save_conversation(uid, source, method, PROMPT_VERSION, conv.model_dump(), stats, _title(conv))
    commit_error = None
    try:
        items = commitments.extract(conv)
        db.replace_commitments(uid, cid, items)
    except Exception as e:
        commit_error = str(e)[:200]
    calls = llm.drain_log()
    db.log_calls(request_id, calls)
    out = {"conversation_id": cid, "method_used": method, "conversation": conv.model_dump(), "analytics": stats,
           "commitments": db.list_commitments(uid, cid), "tone_error": tone_error, "commitment_error": commit_error,
           "latency_ms": round((time.perf_counter() - t0) * 1000),
           "cost_usd": round(sum(c["cost_usd"] for c in calls), 6)}
    out.update(extra or {})
    return out


def analyze_images(images: list[bytes], uid: int, method: str | None = None, source: str = "web",
                   blur: bool = True) -> dict:
    """images must be in chat order (oldest first)."""
    request_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    llm.drain_log()
    convs, used, errors, privacy = [], [], [], []
    for data in images:
        clean, report = anonymise(data, blur_header=blur, blur_phones=blur)
        conv, m, errs = extract(clean, method or config.DEFAULT_METHOD, "image/png")
        convs.append(conv)
        used.append(m)
        errors += errs
        privacy.append(report)
    merged = reconstruct.merge(convs) if len(convs) > 1 else convs[0]
    merged.source = "screenshots" if len(convs) > 1 else "screenshot"
    return _finish(uid, merged, merged.source, ",".join(sorted(set(used))), request_id, t0,
                   {"fallback_errors": errors, "privacy": privacy})


def analyze_text(text: str, uid: int, me_name: str | None = None, source: str = "text") -> dict:
    request_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()
    llm.drain_log()
    conv = textinput.to_conversation(text, me_name, source=source)
    if len(conv.messages) > 300:  # long exports: analyse the most recent part
        conv.messages = conv.messages[-300:]
        conv.quality["truncated_to_last"] = 300
    return _finish(uid, conv, source, "parser", request_id, t0)


def update_transcript(uid: int, cid: int, conv_dict: dict, retone: bool = False) -> dict:
    db = get_db()
    conv = reconstruct.annotate(Conversation.model_validate(conv_dict))
    if retone:
        conv = tone.label_conversation(conv, "few_shot_context")
        db.replace_commitments(uid, cid, commitments.extract(conv))
    stats = analytics.compute(conv)
    db.update_conversation(uid, cid, conv.model_dump(), stats)
    db.log_calls(f"edit-{cid}", llm.drain_log())
    return {"conversation_id": cid, "conversation": conv.model_dump(), "analytics": stats,
            "commitments": db.list_commitments(uid, cid)}


class _UserStore:
    def __init__(self, db):
        self.db = db

    def search(self, uid, emb, k):
        return self.db.search(uid, emb, k)


def suggest_replies(uid: int, cid: int, goal: str = "natural", mode: str | None = None) -> dict:
    db = get_db()
    row = db.get_conversation(uid, cid)
    if not row:
        raise KeyError(cid)
    conv = Conversation.model_validate(row["conversation"])
    t0 = time.perf_counter()
    llm.drain_log()
    corpus = db.style_texts(uid)
    mode = mode or config.REPLY_MODE
    if not corpus and mode != "none":
        mode = "none"
    out = replies.generate(conv, _UserStore(db), uid, mode=mode, goal=goal, corpus=corpus)
    db.save_replies(cid, mode, goal, out["replies"], out["retrieved"])
    calls = llm.drain_log()
    db.log_calls(f"replies-{cid}", calls)
    out.update(latency_ms=round((time.perf_counter() - t0) * 1000), cost_usd=round(sum(c["cost_usd"] for c in calls), 6),
               note=None if corpus else "No style messages saved yet, so replies are not personalised.")
    return out


def refine_reply(uid: int, cid: int, reply: str, instruction: str) -> dict:
    db = get_db()
    row = db.get_conversation(uid, cid)
    if not row:
        raise KeyError(cid)
    t0 = time.perf_counter()
    llm.drain_log()
    text = replies.refine(Conversation.model_validate(row["conversation"]), reply, instruction, db.style_texts(uid))
    db.log_calls(f"refine-{cid}", llm.drain_log())
    return {"text": text, "latency_ms": round((time.perf_counter() - t0) * 1000)}


STYLE_IMPORT_MAX = 150  # most recent own messages taken from one WhatsApp export


def add_style_messages(uid: int, texts: list[str]) -> dict:
    """Save the user's own messages for style matching.

    Skips blanks and messages already saved, embeds everything first, and only then stores: if embedding
    fails (e.g. quota), nothing is stored and the error is raised, so the saved count is never misleading.
    """
    db = get_db()
    texts = list(dict.fromkeys(t.strip() for t in texts if t and len(t.strip()) > 1))
    existing = set(db.style_texts(uid))
    new = [t for t in texts if t not in existing]
    if new:
        embs = llm.embed(new, task="RETRIEVAL_DOCUMENT")  # raises before anything is stored
        db.add_style(uid, new, embs)
    db.log_calls(f"style-{uid}", llm.drain_log())
    return {"added": len(new), "already_saved": len(texts) - len(new), "total": db.count_style(uid)}


def import_style_from_export(uid: int, text: str, me_name: str) -> dict:
    conv = textinput.to_conversation(text, me_name, source="export")
    mine = [m.text for m in conv.messages if m.sender == "me" and m.text]
    out = add_style_messages(uid, mine[-STYLE_IMPORT_MAX:])
    out["found_in_export"] = len(mine)
    if len(mine) > STYLE_IMPORT_MAX:
        out["note"] = f"Imported your most recent {STYLE_IMPORT_MAX} of {len(mine)} messages."
    return out


def style_from_conversation(uid: int, cid: int) -> dict:
    row = get_db().get_conversation(uid, cid)
    conv = Conversation.model_validate(row["conversation"])
    return add_style_messages(uid, [m.text for m in conv.messages if m.sender == "me" and m.text and not m.partial])


def set_reminder(uid: int, item_id: int, hours: float | None = None, at: str | None = None, note: str = "") -> dict:
    """Reminders are only for items the user confirmed, at a time or after N hours the user chose."""
    db = get_db()
    item = db.get_commitment(uid, item_id)
    if not item:
        raise KeyError(item_id)
    if item["status"] == "unconfirmed":
        item = db.update_commitment(uid, item_id, {"status": "confirmed"})
    if at:
        remind_at = datetime.fromisoformat(at)
        if remind_at.tzinfo is None:
            remind_at = remind_at.replace(tzinfo=timezone.utc)
    elif hours:
        remind_at = datetime.now(timezone.utc) + timedelta(hours=float(hours))
    elif item["due_date"]:
        remind_at = datetime.combine(date.fromisoformat(item["due_date"]), datetime.min.time(), timezone.utc) \
            + timedelta(hours=4)  # 09:00 Pakistan time on the due date
    else:
        raise ValueError("Choose a time or a number of hours.")
    rid = db.add_reminder(uid, item_id, remind_at, note or None)
    return {"reminder_id": rid, "remind_at": remind_at.isoformat(), "commitment": item}


def purge_old():
    if config.RETENTION_DAYS > 0:
        get_db().purge_older_than(config.RETENTION_DAYS)
