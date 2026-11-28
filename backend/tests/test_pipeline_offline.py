"""End-to-end tests with a fake Gemini and the in-memory database (no network, no API key)."""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fake_gemini  # noqa: E402

fake_gemini.install()


from app import pipeline  # noqa: E402
from app import db as db_module  # noqa: E402


from app.db import AuthError, MemoryDB  # noqa: E402

IMG = ROOT / "data" / "extraction" / "images" / "syn_001.png"
EXPORT = """12/11/2026, 21:05 - Ali: kal class hai?
12/11/2026, 21:30 - Sara: haan 9 baje
12/11/2026, 21:31 - Ali: ok notes bhej do please
13/11/2026, 09:00 - Sara: main kal tak bhej dungi
13/11/2026, 09:02 - Sara: <Media omitted>
"""


_TEST_DB = MemoryDB()
db_module._db = _TEST_DB


def _user(name="tester"):
    db = _TEST_DB
    uid, token, _ = db.login(name, "1234")
    return db, uid, token


def test_login_and_wrong_pin():
    db, uid, token = _user("pinuser")
    assert db.user_by_token(token)["id"] == uid
    try:
        db.login("pinuser", "9999")
        assert False, "wrong PIN accepted"
    except AuthError:
        pass


def test_screenshots_flow_and_isolation():
    db, uid, _ = _user("alice")
    _, other, _ = _user("bob")
    for method in ("baseline", "vlm", "ocr_llm"):
        r = pipeline.analyze_images([IMG.read_bytes()], uid, method=method)
        assert r["conversation"]["messages"], method
    # two overlapping screenshots (same image twice) merge into one copy
    r2 = pipeline.analyze_images([IMG.read_bytes(), IMG.read_bytes()], uid, method="vlm")
    assert len(r2["conversation"]["messages"]) == 3
    assert r2["conversation"]["quality"]["overlaps"] == [3]
    # tone: low confidence or "ok" -> uncertain
    tones = [m["tone"] for m in r2["conversation"]["messages"]]
    assert "uncertain" in tones
    # commitments found, unconfirmed, linked to source message
    items = r2["commitments"]
    assert items and items[0]["status"] == "unconfirmed" and items[0]["message_index"] == 1
    assert items[0]["due_date"] and items[0]["due_date_assumed"]
    # other users cannot see it
    assert db.get_conversation(other, r2["conversation_id"]) is None
    assert db.list_commitments(other) == []


def test_text_replies_refine_reminders_delete():
    db, uid, _ = _user("carol")
    r = pipeline.analyze_text(EXPORT, uid, me_name="Sara")
    msgs = r["conversation"]["messages"]
    assert [m["sender"] for m in msgs] == ["them", "me", "them", "me", "me"]
    assert msgs[3]["day_label"] == "2026-11-13" and msgs[4]["media"] == "image"
    cid = r["conversation_id"]
    # replies without style corpus fall back to C0
    rep = pipeline.suggest_replies(uid, cid, "clarify")
    assert rep["mode"] == "none" and len(rep["replies"]) == 3
    pipeline.add_style_messages(uid, ["acha theek hai yaar", "ok done 👍", "kal milte hain", "haan bilkul"])
    rep = pipeline.suggest_replies(uid, cid, "natural")
    assert rep["mode"] == "rag_profile" and rep["profile_used"] and len(rep["retrieved"]) == 4
    assert pipeline.refine_reply(uid, cid, rep["replies"][0]["text"], "make it shorter")["text"]
    # reminders only after confirming; fire when due; cancelled when done
    item = db.list_commitments(uid)[0]
    out = pipeline.set_reminder(uid, item["id"], at=(datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat())
    assert out["commitment"]["status"] == "confirmed"
    due = db.due_reminders(uid)
    assert any(d["id"] == out["reminder_id"] for d in due)
    _, other, _ = _user("dave")
    assert db.due_reminders(other) == []  # never shown to another user
    db.update_commitment(uid, item["id"], {"status": "done"})
    assert not any(d["id"] == out["reminder_id"] for d in db.due_reminders(uid))
    # delete everything
    db.delete_all(uid)
    assert db.list_conversations(uid) == [] and db.count_style(uid) == 0 and db.list_commitments(uid) == []
    assert "extraction_vlm" in db.call_stats()
