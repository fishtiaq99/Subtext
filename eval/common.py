"""Shared paths and helpers for the evaluation scripts. Run scripts from the repository root:

    python eval/run_extraction.py --methods baseline,vlm
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

EXTRACT_DIR = DATA / "extraction"
IMAGES = EXTRACT_DIR / "images"
GOLD = EXTRACT_DIR / "gold"
META = EXTRACT_DIR / "meta.csv"
TONE_CSV = DATA / "tone" / "labels.csv"
REPLY_DIR = DATA / "replies"


def read_csv(path):
    # utf-8-sig also reads files saved by Excel as "CSV UTF-8"
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or (list(rows[0].keys()) if rows else [])
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # BOM so Excel shows emoji and Urdu correctly
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def load_meta(split=None):
    rows = read_csv(META)
    return [r for r in rows if split in (None, "all") or r["split"] == split]


def primary_gold(messages):
    """Gold messages used for scoring: hidden or partially visible messages are left out
    ("visibility": "hidden"/"partial", or "partial": true / "hidden": true)."""
    keep = []
    for m in messages:
        vis = str(m.get("visibility", "full")).lower()
        if vis in ("hidden", "partial", "partially_visible") or m.get("partial") or m.get("hidden"):
            continue
        keep.append(m)
    return keep


def load_gold(sid):
    with open(GOLD / f"{sid}.json", encoding="utf-8") as f:
        return json.load(f)


def mime_for(path: Path):
    return {"jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}.get(path.suffix.lower()[1:], "image/png")
