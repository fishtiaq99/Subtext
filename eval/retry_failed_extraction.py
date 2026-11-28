"""Re-run only the screenshots whose API call failed, then report accuracy and API reliability SEPARATELY.

    python eval/retry_failed_extraction.py                 # uses results/extraction_scores.csv
    python eval/retry_failed_extraction.py --attempts 3

A failed call (valid = 0) is not a wrong answer: it says nothing about extraction accuracy. This script
1. re-runs each failed (method, screenshot) up to --attempts times with backoff,
2. writes results/extraction_scores_retried.csv (original rows, failed ones replaced when a retry succeeds),
3. writes results/extraction_reliability.csv with, per method:
     accuracy on successful calls only (message F1, CER, sender and time accuracy)
     failure rate on the first attempt, and failures still left after retrying.
Gold messages marked hidden or partially visible are left out of scoring, as in the primary benchmark
(fields: "visibility": "hidden"/"partial", or "partial": true / "hidden": true).
It does not change run_extraction.py or the original results file.
"""
import argparse
import time

from common import IMAGES, RESULTS, load_gold, load_meta, primary_gold, read_csv, write_csv
from metrics import aggregate, per_screenshot_f1, score_screenshot

from app import llm
from app.extraction.baseline import extract_baseline
from app.extraction.ocr_llm import extract_ocr_llm
from app.extraction.vlm import extract_vlm
from app.preprocess import anonymise

RUNNERS = {"baseline": extract_baseline, "ocr_llm": extract_ocr_llm, "vlm": lambda b: extract_vlm(b, "image/png")}
INT_FIELDS = ["n_gold", "n_pred", "tp", "edits", "chars", "sender_ok", "time_ok", "time_n", "exact", "valid"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default=str(RESULTS / "extraction_scores.csv"))
    ap.add_argument("--attempts", type=int, default=3)
    args = ap.parse_args()
    rows = read_csv(args.scores)
    for r in rows:
        for k in INT_FIELDS:
            if k in r and r[k] != "":
                r[k] = int(float(r[k]))
    meta = {m["id"]: m for m in load_meta("all")}
    first_failures = {}
    for r in rows:
        if str(r.get("run", "1")) != "1":
            continue
        first_failures.setdefault(r["method"], [0, 0])
        first_failures[r["method"]][1] += 1
        if r["valid"] == 0:
            first_failures[r["method"]][0] += 1

    for r in rows:
        if r["valid"] != 0:
            continue
        m = meta[r["id"]]
        img, _ = anonymise((IMAGES / m["file"]).read_bytes())
        gold = primary_gold(load_gold(m["id"])["messages"])
        for attempt in range(1, args.attempts + 1):
            llm.drain_log()
            t0 = time.perf_counter()
            try:
                pred = [x.model_dump() for x in RUNNERS[r["method"]](img).messages]
            except Exception as e:
                print(f"{r['method']} {r['id']} attempt {attempt}: failed ({str(e)[:80]})")
                time.sleep(5 * attempt)
                continue
            s = score_screenshot(pred, gold)
            r.update(s, valid=1, retried=attempt, latency_ms=round((time.perf_counter() - t0) * 1000),
                     cost_usd=sum(c["cost_usd"] for c in llm.drain_log()), f1=round(per_screenshot_f1(s), 4))
            print(f"{r['method']} {r['id']}: recovered on attempt {attempt}, F1 {r['f1']}")
            break

    write_csv(RESULTS / "extraction_scores_retried.csv", rows, list(dict.fromkeys(k for r in rows for k in r)))
    out = []
    for method in sorted({r["method"] for r in rows}):
        rs = [r for r in rows if r["method"] == method and str(r.get("run", "1")) == "1"]
        ok = [r for r in rs if r["valid"] == 1]
        agg = aggregate(ok) if ok else {}
        ff = first_failures.get(method, [0, len(rs)])
        out.append({"method": method, "screenshots": len(rs), "successful": len(ok),
                    "failure_rate_first_attempt": round(ff[0] / ff[1], 4) if ff[1] else "",
                    "failures_after_retry": len(rs) - len(ok),
                    **{f"{k}_successful_only": round(agg[k], 4) if agg.get(k) is not None else ""
                       for k in ("f1", "cer", "sender_acc", "time_acc")}})
    write_csv(RESULTS / "extraction_reliability.csv", out)
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
