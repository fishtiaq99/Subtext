"""Build the labelling sheets for tone and commitments from your corrected gold transcripts.

    python eval/prepare_labels.py

Creates (never overwrites existing files):
  data/tone/labels.csv         every text message with its previous messages as context.
  data/commitments/labels.csv  the same messages, for commitment labels.
Fatima fills label_a, Maham fills label_b, separately (hide the other column). Then run
  python eval/agreement.py tone      and      python eval/agreement.py commitments
Tone labels: neutral, friendly, angry, sarcastic, urgent.
Commitment labels: commitment, conditional, suggestion, request, question, none.
Screenshots in the 'dev' split give dev rows (prompt examples); 'test' screenshots give test rows.
Need more commitment examples? Add rows by hand from your exported chats (same columns, split=test).
"""
import json
import random

from common import DATA, GOLD, load_meta, write_csv


def main():
    rows = []
    for m in load_meta():
        gpath = GOLD / f"{m['id']}.json"
        if not gpath.exists():
            continue
        gold = json.loads(gpath.read_text(encoding="utf-8"))
        if "_draft" in gold:
            print(f"skipping {m['id']}: still a draft")
            continue
        msgs = gold["messages"]
        for i, x in enumerate(msgs):
            if x.get("text") and x.get("visibility", "full") not in ("hidden",):
                ctx = " | ".join(f"{y['sender']}: {y['text']}" for y in msgs[max(0, i - 3):i] if y.get("text"))
                rows.append({"row_id": f"{m['id']}-{i}", "screenshot": m["id"], "split": m["split"],
                             "language": m["language"], "sender": x["sender"], "context": ctx, "text": x["text"],
                             "label_a": "", "label_b": "", "label": ""})
    random.Random(0).shuffle(rows)  # annotators should not label in screenshot order
    for name in ("tone", "commitments"):
        path = DATA / name / "labels.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            print(f"{path} exists - not overwritten")
        else:
            write_csv(path, rows)
            print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
