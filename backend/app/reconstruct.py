"""Conversation reconstruction (deterministic): merge several screenshots, flag quality problems.

Merging: consecutive screenshots of one chat usually overlap (the last bubbles of screenshot 1 are the
first bubbles of screenshot 2). We find the longest overlap where sender and text match, keep one copy,
and prefer the complete version when one copy was cut off at the screen edge. When no overlap is found,
the boundary is flagged as a possible gap: messages may be missing between the two screenshots.
"""
import re
import unicodedata

from .schemas import Conversation, Message


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFKC", t or "").lower()
    return re.sub(r"\s+", " ", t).strip()


def _sim(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a.startswith(b) or b.startswith(a) or a.endswith(b) or b.endswith(a):  # cropped copy
        return 0.95
    from difflib import SequenceMatcher

    return SequenceMatcher(None, a, b).ratio()


def _same(m1: Message, m2: Message) -> bool:
    if m1.sender != m2.sender:
        return False
    if m1.time and m2.time and m1.time != m2.time:
        return False
    if m1.media or m2.media:
        return m1.media == m2.media
    return _sim(m1.text, m2.text) >= 0.85


def _overlap(a: list[Message], b: list[Message]) -> int:
    for k in range(min(len(a), len(b)), 0, -1):
        if all(_same(a[len(a) - k + i], b[i]) for i in range(k)):
            return k
    return 0


def merge(convs: list[Conversation]) -> Conversation:
    if not convs:
        return Conversation(messages=[])
    msgs = [m.model_copy(deep=True) for m in convs[0].messages]
    report = {"screenshots": len(convs), "overlaps": [], "possible_gaps": 0}
    for conv in convs[1:]:
        nxt = [m.model_copy(deep=True) for m in conv.messages]
        k = _overlap(msgs, nxt)
        for i in range(k):  # keep the more complete copy of each overlapping bubble
            old, new = msgs[len(msgs) - k + i], nxt[i]
            if len(new.text or "") > len(old.text or "") or (old.partial and not new.partial):
                new.tone = old.tone or new.tone
                msgs[len(msgs) - k + i] = new
            msgs[len(msgs) - k + i].partial = old.partial and new.partial
        if k == 0 and msgs and nxt:
            nxt[0].flags.append("possible_gap_before")
            report["possible_gaps"] += 1
        report["overlaps"].append(k)
        msgs += nxt[k:]
    first = convs[0]
    return Conversation(app=first.app, contact_name=first.contact_name, messages=msgs,
                        source="screenshots" if len(convs) > 1 else first.source, quality=report)


def _mins(t):
    h, m = t.split(":")
    return int(h) * 60 + int(m)


def annotate(conv: Conversation) -> Conversation:
    """Add per-message flags and a quality summary. Never deletes or changes message content."""
    prev = None
    for i, m in enumerate(conv.messages):
        m.flags = [f for f in m.flags if f in ("possible_gap_before",)]
        if m.partial:
            m.flags.append("cut_off")
        if not m.time:
            m.flags.append("no_time")
        elif prev is not None and not m.day_label and not m.date and _mins(m.time) < _mins(prev) - 5:
            m.flags.append("time_out_of_order")  # earlier than the message above, with no day separator
        if m.time:
            prev = m.time
        if m.day_label:
            prev = m.time
    msgs = conv.messages
    q = dict(conv.quality or {})
    q.update({
        "messages": len(msgs),
        "with_time": sum(1 for m in msgs if m.time),
        "cut_off": sum(1 for m in msgs if m.partial),
        "time_out_of_order": sum(1 for m in msgs if "time_out_of_order" in m.flags),
        "possible_gaps": sum(1 for m in msgs if "possible_gap_before" in m.flags),
        "has_dates": any(m.date for m in msgs),
    })
    warnings = []
    if q["cut_off"]:
        warnings.append(f"{q['cut_off']} message(s) are cut off at the screen edge; their text may be incomplete.")
    if q["possible_gaps"]:
        warnings.append("Some screenshots do not overlap, so messages may be missing between them.")
    if q["time_out_of_order"]:
        warnings.append("Some times go backwards without a date separator; please check the order.")
    if msgs and q["with_time"] < len(msgs) / 2:
        warnings.append("Fewer than half the messages have a visible time, so timing statistics are limited.")
    q["warnings"] = warnings
    conv.quality = q
    return conv
