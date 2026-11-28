"""Inter-annotator agreement.

    python eval/agreement.py tone          # Cohen's kappa on label_a vs label_b; fills `label` where you agree
    python eval/agreement.py commitments   # same for commitment labels
    python eval/agreement.py extraction    # compares data/extraction/gold with a second annotation in gold_b

Disagreements go to results/<task>_disagreements.csv. Decide them together, type the decision into the `label`
column of the labels file, and re-run.
"""
import json
import sys

from common import DATA, EXTRACT_DIR, GOLD, RESULTS, read_csv, write_csv
from metrics import aggregate, cohen_kappa, score_screenshot

LABELS = {"tone": {"neutral", "friendly", "angry", "sarcastic", "urgent"},
          "commitments": {"commitment", "conditional", "suggestion", "request", "question", "none"}}


def labels(task):
    path = DATA / task / "labels.csv"
    rows = read_csv(path)
    allowed = LABELS[task]
    both = [r for r in rows if r["label_a"].strip() and r["label_b"].strip()]
    bad = [r for r in both if r["label_a"].strip().lower() not in allowed or r["label_b"].strip().lower() not in allowed]
    if bad:
        print(f"{len(bad)} rows use labels outside {sorted(allowed)}, e.g. {bad[0]['row_id']}. Fix them first.")
    both = [r for r in both if r not in bad]
    if not both:
        raise SystemExit("No rows have both label_a and label_b filled in yet.")
    a = [r["label_a"].strip().lower() for r in both]
    b = [r["label_b"].strip().lower() for r in both]
    k = cohen_kappa(a, b)
    agree = sum(x == y for x, y in zip(a, b))
    print(f"Double-labelled rows: {len(both)}   raw agreement: {agree / len(both):.3f}   Cohen's kappa: {k:.3f}")
    dis = []
    for r in rows:
        la, lb = r["label_a"].strip().lower(), r["label_b"].strip().lower()
        if la and la == lb and not r["label"].strip():
            r["label"] = la
        elif la and lb and la != lb and not r["label"].strip():
            dis.append(r)
    write_csv(path, rows)
    write_csv(RESULTS / f"{task}_disagreements.csv", dis)
    write_csv(RESULTS / f"agreement_{task}.csv", [{"rows": len(both), "raw_agreement": round(agree / len(both), 4),
                                                  "cohen_kappa": round(k, 4)}])
    print(f"{len(dis)} disagreements to resolve -> results/{task}_disagreements.csv")


def extraction():
    rows = []
    for p in sorted((EXTRACT_DIR / "gold_b").glob("*.json")):
        a = json.loads((GOLD / p.name).read_text(encoding="utf-8"))["messages"]
        b = json.loads(p.read_text(encoding="utf-8"))["messages"]
        rows.append(score_screenshot(b, a))
    agg = aggregate(rows)
    print(f"Screenshots annotated twice: {agg['screenshots']}")
    print(f"Message F1 between annotators: {agg['f1']:.3f}   CER: {agg['cer']:.4f}   sender agreement: {agg['sender_acc']:.3f}")
    write_csv(RESULTS / "agreement_extraction.csv", [agg])


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "tone"
    extraction() if task == "extraction" else labels(task)
