"""Observable communication statistics. Pure Python, no AI: every number is computed, never generated.

Each statistic says whether the available messages support it. When they don't, it is reported as
"not enough data" instead of a number. Cut-off messages and messages next to a possible gap are left out of
timing. Without dates, a time that goes backwards is assumed to be the next day.
"""
import re
from datetime import date
from statistics import median

from .schemas import Conversation

QUESTION_WORDS = re.compile(
    r"\?|\b(kya|kab|kahan|kaise|kaisay|kyun|kyu|kaun|kitna|kitne|what|when|where|why|how|who|can you|could you|will you)\b",
    re.I)
NEW_CONVO_GAP_MIN = 180   # 3+ hours without messages = a new conversation start
MIN_REPLY_GAPS = 3        # replies needed before a median reply time is shown
MIN_STARTS = 2


def _minutes(t):
    h, m = t.split(":")
    return int(h) * 60 + int(m)


def _fmt(mins):
    if mins is None:
        return None
    mins = int(round(mins))
    if mins < 60:
        return f"{mins} min"
    if mins < 1440:
        h, m = divmod(mins, 60)
        return f"{h} h {m} min" if m else f"{h} h"
    d, rest = divmod(mins, 1440)
    return f"{d} d {rest // 60} h"


def _timeline(conv):
    """Absolute minutes per message (None when unknown or unreliable)."""
    out, offset, last, last_date = [], 0, None, None
    for m in conv.messages:
        if not m.time or m.partial:
            out.append(None)
            continue
        t = _minutes(m.time)
        if m.date:
            if last_date is None:
                last_date = date.fromisoformat(m.date)
            offset = (date.fromisoformat(m.date) - last_date).days * 1440
            cur = t + offset
        else:
            if m.day_label and last is not None and t + offset <= last:
                offset += 1440
            if last is not None and t + offset < last:
                offset += 1440
            cur = t + offset
        last = cur
        out.append(cur)
    return out


def compute(conv: Conversation) -> dict:
    msgs = conv.messages
    counts = {"me": sum(m.sender == "me" for m in msgs), "them": sum(m.sender == "them" for m in msgs)}
    tl = _timeline(conv)
    has_dates = any(m.date for m in msgs)

    reply_gaps = {"me": [], "them": []}
    starts = {"me": 0, "them": 0}
    longest_gap, prev_t, prev_sender, timing_breaks = None, None, None, 0
    for i, m in enumerate(msgs):
        t = tl[i]
        if "possible_gap_before" in m.flags:
            prev_t, timing_breaks = None, timing_breaks + 1  # never measure across a possible gap
        if i == 0:
            starts[m.sender] += 1
        elif t is not None and prev_t is not None:
            gap = t - prev_t
            if gap >= NEW_CONVO_GAP_MIN:
                starts[m.sender] += 1
            elif m.sender != prev_sender:
                reply_gaps[m.sender].append(gap)
            if longest_gap is None or gap > longest_gap:
                longest_gap = gap
        if t is not None:
            prev_t = t
        prev_sender = m.sender

    pending_on_me = pending_on_them = 0
    for m in reversed(msgs):
        if m.sender != msgs[-1].sender:
            break
        if m.sender == "them":
            pending_on_me += 1
        else:
            pending_on_them += 1

    unanswered = []
    for i, m in enumerate(msgs):
        if m.sender == "them" and QUESTION_WORDS.search(m.text or "") and not any(x.sender == "me" for x in msgs[i + 1:]):
            unanswered.append(m.text)

    med = {s: (median(v) if len(v) >= MIN_REPLY_GAPS else None) for s, v in reply_gaps.items()}
    n_starts = sum(starts.values())
    with_time = sum(1 for t in tl if t is not None)

    reliability = {
        "message_counts": {"ok": True, "note": "Counts cover only the messages provided."},
        "median_reply": {
            s: {"ok": med[s] is not None,
                "note": (f"Based on {len(reply_gaps[s])} replies." if med[s] is not None else
                         f"Not enough data: needs {MIN_REPLY_GAPS}+ replies with visible times "
                         f"(found {len(reply_gaps[s])}).")}
            for s in ("me", "them")},
        "conversation_starts": {
            "ok": n_starts >= MIN_STARTS and (has_dates or any(m.day_label for m in msgs) or n_starts > 1),
            "note": (f"Based on {n_starts} conversation starts." if n_starts >= MIN_STARTS else
                     "Not enough data: only one conversation start is visible.")},
        "unanswered_questions": {"ok": True, "note": "As far as these messages show; later replies may exist."},
        "longest_gap": {"ok": longest_gap is not None and with_time >= 2,
                        "note": "Approximate without dates." if not has_dates else "From message dates and times."},
    }
    tones = {}
    for m in msgs:
        if m.tone:
            key = f"{m.sender}:{m.tone}"
            tones[key] = tones.get(key, 0) + 1

    return {
        "message_counts": counts,
        "median_reply_minutes": med,
        "median_reply_text": {s: _fmt(v) for s, v in med.items()},
        "conversation_starts": starts if reliability["conversation_starts"]["ok"] else None,
        "longest_gap_text": _fmt(longest_gap) if reliability["longest_gap"]["ok"] else None,
        "pending_on_me": pending_on_me,
        "pending_on_them": pending_on_them,
        "unanswered_questions": unanswered,
        "double_texts": {s: sum(1 for i in range(1, len(msgs)) if msgs[i].sender == s == msgs[i - 1].sender)
                         for s in ("me", "them")},
        "tone_counts": tones,
        "times_found": with_time,
        "timing_breaks": timing_breaks,
        "reliability": reliability,
        "note": "Observed from the messages provided only. Times without dates are approximate.",
    }
