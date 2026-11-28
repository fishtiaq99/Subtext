"""Tests for quota-safe style saving. Uses an isolated MemoryDB and a fake Gemini (no network, no Supabase)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fake_gemini  # noqa: E402

fake_gemini.install()

from app import db as db_module, llm, pipeline  # noqa: E402
from app.db import MemoryDB  # noqa: E402


def _fresh():
    db_module._db = MemoryDB()
    uid, _, _ = db_module._db.login("styleuser", "1234")
    return db_module._db, uid


def test_skips_already_saved_messages():
    db, uid = _fresh()
    r1 = pipeline.add_style_messages(uid, ["acha theek hai", "haan yaar", "haan yaar", " "])
    assert r1["added"] == 2 and r1["total"] == 2
    r2 = pipeline.add_style_messages(uid, ["haan yaar", "kal milte hain"])
    assert r2["added"] == 1 and r2["already_saved"] == 1 and r2["total"] == 3


def test_quota_error_saves_nothing():
    db, uid = _fresh()
    pipeline.add_style_messages(uid, ["first message"])
    real = llm.embed

    def boom(texts, task="RETRIEVAL_DOCUMENT"):
        raise llm.EmbeddingQuotaError("Gemini's embedding limit has been reached.")

    llm.embed = boom
    try:
        try:
            pipeline.add_style_messages(uid, ["second", "third"])
            assert False, "should have raised"
        except llm.EmbeddingQuotaError:
            pass
    finally:
        llm.embed = real
    assert db.count_style(uid) == 1  # the existing message is kept, nothing partial added


def test_retry_delay_parsing():
    assert llm._retry_delay("Please retry in 25.3s.") == 25.3
    assert llm._retry_delay("{'retryDelay': '39s'}") == 39.0
    assert llm._is_quota("429 RESOURCE_EXHAUSTED") and not llm._is_quota("500 INTERNAL")
