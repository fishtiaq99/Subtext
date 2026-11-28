"""Unit tests for the deterministic parts. Run from backend/:  python -m pytest -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))

from app import analytics
from app.extraction.baseline import to_24h
from app.extraction.validate import to_conversation
from app.schemas import Conversation, Message
from app.tone import lexicon_label
from metrics import align, cohen_kappa, levenshtein, score_screenshot


def conv(*msgs):
    return Conversation(messages=[Message(sender=s, text=t, time=tm) for s, t, tm in msgs])


def test_reply_gaps_and_reliability():
    c = conv(("them", "kal class hai?", "21:00"), ("me", "haan 9 baje", "21:30"),
             ("them", "ok", "21:31"), ("them", "notes bhejo please", "21:40"))
    a = analytics.compute(c)
    assert a["median_reply_minutes"]["me"] is None  # only 1 reply: not enough data
    assert not a["reliability"]["median_reply"]["me"]["ok"]
    assert a["pending_on_me"] == 2
    assert a["unanswered_questions"] == []  # the question was answered
    many = conv(*[(("them", "q?", f"10:{i*2:02d}") if i % 2 == 0 else ("me", "a", f"10:{i*2:02d}")) for i in range(8)])
    b = analytics.compute(many)
    assert b["median_reply_minutes"]["me"] == 2 and b["reliability"]["median_reply"]["me"]["ok"]


def test_unanswered_question_and_midnight():
    c = conv(("me", "done?", "23:50"), ("them", "kab milna hai?", "00:10"))
    a = analytics.compute(c)
    assert a["longest_gap_text"] == "20 min"  # crosses midnight
    assert a["unanswered_questions"] == ["kab milna hai?"]


def test_time_conversion_and_validation():
    assert to_24h("9:05 pm") == "21:05"
    assert to_24h("12:10 am") == "00:10"
    c = to_conversation({"messages": [{"sender": "Right", "text": "hi", "time": "7:5"},
                                      {"sender": "left", "text": "yo", "time": "07:05"},
                                      {"sender": "???", "text": "dropped"}]})
    assert [m.sender for m in c.messages] == ["me", "them"]
    assert c.messages[0].time is None and c.messages[1].time == "07:05"


def test_lexicon():
    assert lexicon_label("jaldi batao please") == "urgent"
    assert lexicon_label("hahaha yaar") == "friendly"
    assert lexicon_label("class 2 baje hai") == "neutral"


def test_metrics():
    assert levenshtein("kitten", "sitting") == 3
    gold = [{"sender": "them", "text": "kya scene hai"}, {"sender": "me", "text": "kuch nahi"}]
    pred = [{"sender": "them", "text": "kya scene hai"}, {"sender": "them", "text": "kuch nahi."},
            {"sender": "me", "text": "extra"}]
    assert len(align(pred, gold)) == 2
    s = score_screenshot(pred, gold)
    assert s["tp"] == 2 and s["sender_ok"] == 1 and s["n_pred"] == 3
    assert abs(cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) - 1.0) < 1e-9


def test_due_dates_and_keywords():
    from datetime import date
    from app.commitments import keyword_kind, resolve_due
    base = date(2026, 11, 23)  # a Monday
    assert resolve_due("kal", base) == date(2026, 11, 24)
    assert resolve_due("by Friday", base) == date(2026, 11, 27)
    assert resolve_due("aaj raat", base) == base
    assert keyword_kind("agar time mila to main aa jaungi") == "conditional"
    assert keyword_kind("main kal bhej dungi") == "commitment"
    assert keyword_kind("notes bhej do please") == "request"


def test_style_profile_and_tone_rules():
    from app import style
    from app.tone import is_ambiguous_short
    p = style.profile(["acha theek hai yaar", "haan main aa jaungi 😂", "ok done"])
    assert p["language"] in ("mostly Roman Urdu", "mixed Roman Urdu and English") and p["favourite_emojis"] == ["😂"]
    assert style.distance(["acha yaar"], ["acha theek hai yaar", "haan yaar"]) < \
        style.distance(["Dear Sir, I would appreciate a response."], ["acha theek hai yaar", "haan yaar"])
    assert is_ambiguous_short("ok") and is_ambiguous_short("whatever") and not is_ambiguous_short("kal class hai?")


def test_merge_overlap_and_gap():
    from app.reconstruct import annotate, merge
    a = conv(("them", "one", "10:00"), ("me", "two", "10:01"), ("them", "three", "10:02"))
    b = conv(("me", "two", "10:01"), ("them", "three", "10:02"), ("me", "four", "10:05"))
    m = merge([a, b])
    assert [x.text for x in m.messages] == ["one", "two", "three", "four"]
    c = conv(("me", "far later", "18:00"))
    g = annotate(merge([a, c]))
    assert "possible_gap_before" in g.messages[-1].flags and g.quality["possible_gaps"] == 1
