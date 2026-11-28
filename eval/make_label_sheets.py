"""Build the tone and commitment labelling sheets from WhatsApp exports (no gold transcripts needed).

Uses the same exports as the reply experiment: data/replies/owners.csv + data/replies/exports/<owner>/*.txt

    python eval/make_label_sheets.py

Writes (refuses to overwrite existing sheets):
  data/tone/labels.csv          150 random messages (25 dev, 125 test)
  data/commitments/labels.csv   200 messages: 100 that look like promises/requests/suggestions + 100 random others
                                (25 dev, 175 test). Promises are rare in chat, so without this enrichment the test
                                set would have almost none. Say this in the limitations.
Each row has the 3 previous messages as context. Names are replaced by me/them.

Labelling (each of you SEPARATELY, without looking at the other's column):
  Fatima fills label_a, Maham fills label_b. Open in Excel or Google Sheets.
  In Excel save with File > Save As > "CSV UTF-8 (Comma delimited)", otherwise emoji and Urdu letters break.
Tone labels:        neutral, friendly, angry, sarcastic, urgent
Commitment labels:  commitment, conditional, suggestion, request, question, none
Then: python eval/agreement.py tone   and   python eval/agreement.py commitments
"""
import argparse
import csv
import random

from common import DATA, REPLY_DIR, write_csv

from app.commitments import keyword_kind
from app.textinput import parse_lines


def load_messages():
    owners = list(csv.DictReader(open(REPLY_DIR / "owners.csv", encoding="utf-8-sig")))
    msgs = []
    for o in owners:
        for f in sorted((REPLY_DIR / "exports" / o["owner"]).glob("*.txt")):
            rows = parse_lines(f.read_text(encoding="utf-8", errors="ignore"))
            rows = [r for r in rows if r.get("text") and "omitted" not in r["text"].lower()
                    and "message was deleted" not in r["text"].lower() and "deleted this message" not in r["text"].lower()]
            for i, r in enumerate(rows):
                who = lambda x: "me" if x["name"].strip().lower() == o["name_in_export"].strip().lower() else "them"
                ctx = " | ".join(f"{who(y)}: {y['text']}" for y in rows[max(0, i - 3):i])
                msgs.append({"row_id": f"{o['owner']}-{f.stem}-{i}", "screenshot": f"{o['owner']}/{f.name}",
                             "language": o.get("language", ""), "sender": who(r), "context": ctx,
                             "text": r["text"].replace("\n", " ")})
    return msgs


def split(rows, n_dev):
    for i, r in enumerate(rows):
        r["split"] = "dev" if i < n_dev else "test"
        r.update(label_a="", label_b="", label="")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tone", type=int, default=150)
    ap.add_argument("--commitments", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    msgs = load_messages()
    print(f"{len(msgs)} messages found in the exports")
    if len(msgs) < args.tone:
        raise SystemExit("Not enough messages: add more exports.")
    cols = ["row_id", "screenshot", "split", "language", "sender", "context", "text", "label_a", "label_b", "label"]

    tone_path = DATA / "tone" / "labels.csv"
    tone_path.parent.mkdir(parents=True, exist_ok=True)
    if tone_path.exists():
        print(f"{tone_path} already exists - not overwritten")
    else:
        rows = split(rng.sample(msgs, args.tone), 25)
        write_csv(tone_path, rows, cols)
        print(f"wrote {len(rows)} rows to {tone_path}")

    com_path = DATA / "commitments" / "labels.csv"
    com_path.parent.mkdir(parents=True, exist_ok=True)
    if com_path.exists():
        print(f"{com_path} already exists - not overwritten")
    else:
        half = args.commitments // 2
        cands = [m for m in msgs if keyword_kind(m["text"]) in ("commitment", "conditional", "request", "suggestion")]
        picked = rng.sample(cands, min(half, len(cands)))
        ids = {m["row_id"] for m in picked}
        others = [m for m in msgs if m["row_id"] not in ids]
        picked += rng.sample(others, min(args.commitments - len(picked), len(others)))
        rng.shuffle(picked)
        rows = split([dict(m) for m in picked], 25)
        write_csv(com_path, rows, cols)
        print(f"wrote {len(rows)} rows to {com_path} ({len(cands)} promise-like candidates found)")


if __name__ == "__main__":
    main()
