"""Multi-screenshot reconstruction: overlap merging vs simple concatenation (baseline).

Data: data/merge/pairs.csv with columns  id,files,overlapping
  files        image file names in data/extraction/images, in chat order, separated by ';'
  overlapping  yes if consecutive screenshots share messages, no if messages are missing between them
and data/merge/gold/<id>.json: the correct combined transcript ({"messages": [...]}, each message once).
Make about 20 sets: take 2-3 consecutive screenshots of the same chat (some overlapping, a few with a gap).

    python eval/run_merge.py --method vlm
Metrics: message F1 against the combined gold, duplicated messages left in, and gap detection accuracy
(a 'possible gap' marker should appear exactly when overlapping = no).
"""
import argparse
import json

from common import DATA, IMAGES, RESULTS, read_csv, write_csv
from metrics import aggregate, score_screenshot

from app.extraction import extract
from app.preprocess import anonymise
from app.reconstruct import annotate, merge
from app.schemas import Conversation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="vlm")
    args = ap.parse_args()
    sets = read_csv(DATA / "merge" / "pairs.csv")
    rows = {"merge": [], "concatenate": []}
    detail = []
    for s in sets:
        convs = []
        for f in s["files"].split(";"):
            img, _ = anonymise((IMAGES / f.strip()).read_bytes())
            convs.append(extract(img, args.method)[0])
        gold = json.loads((DATA / "merge" / "gold" / f"{s['id']}.json").read_text(encoding="utf-8"))["messages"]
        merged = annotate(merge(convs))
        concat = Conversation(messages=[m for c in convs for m in c.messages])
        for name, conv in (("merge", merged), ("concatenate", concat)):
            pred = [m.model_dump() for m in conv.messages]
            sc = score_screenshot(pred, gold)
            rows[name].append(sc)
            gap_found = any("possible_gap_before" in m.flags for m in conv.messages)
            gap_true = s["overlapping"].strip().lower() == "no"
            detail.append({"id": s["id"], "method": name, "gold": sc["n_gold"], "pred": sc["n_pred"], "matched": sc["tp"],
                           "extra_or_duplicate": sc["n_pred"] - sc["tp"], "gap_expected": gap_true,
                           "gap_flagged": gap_found if name == "merge" else ""})
        print(s["id"], "done")
    summary = []
    for name, rs in rows.items():
        agg = aggregate(rs)
        d = [x for x in detail if x["method"] == name]
        gaps = [x for x in d if x["gap_flagged"] != ""]
        summary.append({"method": name, "sets": len(rs), "message_f1": round(agg["f1"], 4),
                        "precision": round(agg["precision"], 4),
                        "extra_or_duplicate_messages": sum(x["extra_or_duplicate"] for x in d),
                        "gap_detection_accuracy": round(sum(x["gap_flagged"] == x["gap_expected"] for x in gaps) / len(gaps), 4)
                        if gaps else ""})
    write_csv(RESULTS / "merge_detail.csv", detail)
    write_csv(RESULTS / "merge_summary.csv", summary)
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
