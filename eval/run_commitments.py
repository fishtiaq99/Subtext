"""Commitment extraction evaluation: keyword rules vs zero-shot vs few-shot (both read each message with context).

    python eval/run_commitments.py
Uses the test rows of data/commitments/labels.csv that have a final `label`.
Main metric: precision / recall / F1 for 'commitment' (the items that become pending tasks), plus macro-F1 over the
six kinds and a confusion matrix showing whether conditionals and suggestions are confused with commitments.
Writes results/commitments_summary.csv, commitments_confusion_<method>.csv, commitments_errors.csv.
"""
import argparse
import time

from common import DATA, RESULTS, read_csv, write_csv
from llm_cache import QuotaStop, install
from llm_cache import summary as cache_summary
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from app import llm
from app.commitments import KINDS, keyword_kind, llm_kinds

BATCH = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="keywords,zero_shot,few_shot")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    install()
    rows = [r for r in read_csv(DATA / "commitments" / "labels.csv")
            if r["split"] == args.split and r["label"].strip() in KINDS]
    print(f"{len(rows)} labelled {args.split} messages")
    gold = [r["label"] for r in rows]
    summary, errors = [], []
    for method in args.methods.split(","):
        preds, cost, t_all = [], 0.0, time.perf_counter()
        if method == "keywords":
            preds = [keyword_kind(r["text"]) for r in rows]
        else:
            for i in range(0, len(rows), BATCH):
                chunk = rows[i:i + BATCH]
                llm.drain_log()
                try:
                    out = llm_kinds([r["text"] for r in chunk], [r["sender"] for r in chunk],
                                    [r["context"] for r in chunk], few_shot=method == "few_shot",
                                    component=f"commitments_{method}")
                    preds += [o["kind"] for o in out]
                except QuotaStop:
                    print(f"\n*** Daily quota reached during '{method}'. Run the same command again later; completed "
                          "calls come from the cache. ***")
                    write_csv(RESULTS / "commitments_summary.csv", summary)
                    write_csv(RESULTS / "commitments_errors.csv", errors)
                    print(cache_summary())
                    return
                except Exception as e:
                    print("  ! batch failed:", str(e)[:120])
                    preds += ["none"] * len(chunk)
                cost += sum(c["cost_usd"] for c in llm.drain_log())
        ms = (time.perf_counter() - t_all) * 1000 / max(1, len(rows))
        p, r, f, _ = precision_recall_fscore_support(gold, preds, labels=["commitment"], zero_division=0)
        cm = confusion_matrix(gold, preds, labels=KINDS)
        write_csv(RESULTS / f"commitments_confusion_{method}.csv",
                  [{"gold\\pred": KINDS[i], **{KINDS[j]: int(cm[i][j]) for j in range(len(KINDS))}} for i in range(len(KINDS))])
        summary.append({"method": method, "n": len(rows), "commitment_precision": round(p[0], 4),
                        "commitment_recall": round(r[0], 4), "commitment_f1": round(f[0], 4),
                        "macro_f1_all_kinds": round(f1_score(gold, preds, labels=KINDS, average="macro", zero_division=0), 4),
                        "ms_per_message": round(ms, 1), "cost_usd_per_message": round(cost / max(1, len(rows)), 7)})
        errors += [{"method": method, "row_id": x["row_id"], "text": x["text"], "context": x["context"], "gold": g,
                    "pred": pr, "cause": ""} for x, g, pr in zip(rows, gold, preds) if g != pr]
        print(summary[-1])
    write_csv(RESULTS / "commitments_summary.csv", summary)
    write_csv(RESULTS / "commitments_errors.csv", errors)
    print(cache_summary())


if __name__ == "__main__":
    main()
