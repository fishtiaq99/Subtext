"""Tone evaluation: keyword rules vs zero-shot vs few-shot vs few-shot WITH context (the product method).

    python eval/run_tone.py
Few-shot examples come from the DEV rows of data/tone/labels.csv (two per label) when available, otherwise from the
built-in list in backend/app/tone.py. Test rows are never used as examples.
Also reports accuracy on short ambiguous messages ("ok", "fine", "whatever") and accuracy by confidence band, which
shows whether the 'uncertain' threshold in the product is sensible.
Writes results/tone_summary.csv, tone_confusion_<method>.csv, tone_errors.csv, tone_scores.csv.
"""
import argparse
import random
import time

import sys

from common import RESULTS, TONE_CSV, read_csv, write_csv
from llm_cache import QuotaStop, install
from llm_cache import summary as cache_summary
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from app import llm
from app.tone import UNCERTAIN_BELOW, is_ambiguous_short, lexicon_label, llm_labels

LABELS = ["neutral", "friendly", "angry", "sarcastic", "urgent"]
BATCH = 20


def dev_examples(rows, per_label=2, seed=0):
    rng = random.Random(seed)
    out = []
    for lab in LABELS:
        cands = [r for r in rows if r["split"] == "dev" and r["label"] == lab]
        out += [(r["text"], lab) for r in rng.sample(cands, min(per_label, len(cands)))]
    return out or None


def predict(method, rows, examples):
    if method == "lexicon":
        return [lexicon_label(r["text"]) for r in rows], [None] * len(rows), 0.0
    preds, confs, cost = [], [], 0.0
    for i in range(0, len(rows), BATCH):
        chunk = rows[i:i + BATCH]
        llm.drain_log()
        try:
            labs, cs = llm_labels([r["text"] for r in chunk], [r["sender"] for r in chunk],
                                  few_shot=method != "zero_shot", examples=examples,
                                  contexts=[r["context"] for r in chunk] if method == "few_shot_context" else None,
                                  component=f"tone_{method}")
        except QuotaStop:
            raise
        except Exception as e:
            print("  ! batch failed:", str(e)[:120])
            labs, cs = ["neutral"] * len(chunk), [0.0] * len(chunk)
        cost += sum(c["cost_usd"] for c in llm.drain_log())
        preds += labs
        confs += cs
    return preds, confs, cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="lexicon,zero_shot,few_shot,few_shot_context")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    install()
    all_rows = read_csv(TONE_CSV)
    rows = [r for r in all_rows if r["split"] == args.split and r["label"].strip() in LABELS]
    print(f"{len(rows)} labelled {args.split} messages")
    examples = dev_examples(all_rows)
    gold = [r["label"] for r in rows]
    amb = [i for i, r in enumerate(rows) if is_ambiguous_short(r["text"])]

    summary, scores, errors = [], [], []
    for method in args.methods.split(","):
        t0 = time.perf_counter()
        try:
            preds, confs, cost = predict(method, rows, examples)
        except QuotaStop:
            print(f"\n*** Daily quota reached during '{method}'. Finished methods are saved; run the same command "
                  "again later and completed calls come from the cache. ***")
            break
        ms = (time.perf_counter() - t0) * 1000 / max(1, len(rows))
        rep = classification_report(gold, preds, labels=LABELS, output_dict=True, zero_division=0)
        cm = confusion_matrix(gold, preds, labels=LABELS)
        write_csv(RESULTS / f"tone_confusion_{method}.csv",
                  [{"gold\\pred": LABELS[i], **{LABELS[j]: int(cm[i][j]) for j in range(5)}} for i in range(5)])
        row = {"method": method, "n": len(rows), "accuracy": round(rep["accuracy"], 4),
               "macro_f1": round(f1_score(gold, preds, labels=LABELS, average="macro", zero_division=0), 4),
               "ambiguous_n": len(amb),
               "ambiguous_accuracy": round(sum(preds[i] == gold[i] for i in amb) / len(amb), 4) if amb else "",
               "ms_per_msg": round(ms, 1), "cost_usd_per_msg": round(cost / max(1, len(rows)), 7)}
        if confs[0] is not None:
            hi = [i for i, c in enumerate(confs) if c >= UNCERTAIN_BELOW]
            lo = [i for i, c in enumerate(confs) if c < UNCERTAIN_BELOW]
            row["acc_confident"] = round(sum(preds[i] == gold[i] for i in hi) / len(hi), 4) if hi else ""
            row["acc_low_confidence"] = round(sum(preds[i] == gold[i] for i in lo) / len(lo), 4) if lo else ""
            row["share_low_confidence"] = round(len(lo) / len(rows), 4)
        for lab in LABELS:
            row[f"f1_{lab}"] = round(rep[lab]["f1-score"], 3)
        for lang in sorted({r["language"] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r["language"] == lang]
            row[f"macro_f1_{lang}"] = round(f1_score([gold[i] for i in idx], [preds[i] for i in idx], labels=LABELS,
                                                     average="macro", zero_division=0), 4)
        summary.append(row)
        for r, p, c in zip(rows, preds, confs):
            scores.append({"method": method, "row_id": r["row_id"], "gold": r["label"], "pred": p, "confidence": c})
            if p != r["label"]:
                errors.append({"method": method, "row_id": r["row_id"], "language": r["language"], "text": r["text"],
                               "context": r["context"], "gold": r["label"], "pred": p, "confidence": c, "cause": ""})
        print(f"{method}: macro-F1 {row['macro_f1']}  ambiguous acc {row['ambiguous_accuracy']}")

    write_csv(RESULTS / "tone_summary.csv", summary, list(dict.fromkeys(k for s in summary for k in s)))
    write_csv(RESULTS / "tone_scores.csv", scores)
    write_csv(RESULTS / "tone_errors.csv", errors)
    print(cache_summary())


if __name__ == "__main__":
    main()
