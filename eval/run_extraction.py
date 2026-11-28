"""Research question experiment: B0 (Tesseract + rules) vs P1 (OCR + LLM) vs V1 (direct VLM).

Usage (from the repo root):
    python eval/run_extraction.py --methods baseline,ocr_llm,vlm --split test --runs 1
    python eval/run_extraction.py --methods vlm --runs 3          # repeated runs for Assignment 4

Images are blurred exactly as in the product before extraction. Writes, in results/:
  extraction_scores.csv     one row per (method, run, screenshot)
  extraction_summary.csv    metrics per method, overall and per language / theme / app
  extraction_errors.csv     every unmatched or wrong message, for the error analysis
  extraction_significance.csv  paired bootstrap of F1 and sender accuracy vs the baseline
"""
import argparse
import json
import time
from collections import defaultdict

from common import IMAGES, RESULTS, load_gold, load_meta, mime_for, primary_gold, write_csv
from metrics import aggregate, align, paired_bootstrap, per_screenshot_f1, score_screenshot

from app import llm
from app.extraction.baseline import extract_baseline
from app.extraction.ocr_llm import extract_ocr_llm
from app.extraction.vlm import extract_vlm
from app.preprocess import anonymise

RUNNERS = {
    "baseline": lambda img, mime: extract_baseline(img),
    "ocr_llm": lambda img, mime: extract_ocr_llm(img),
    "vlm": lambda img, mime: extract_vlm(img, mime),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="baseline,vlm")
    ap.add_argument("--split", default="test")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="only the first N screenshots (for a quick check)")
    args = ap.parse_args()

    meta = load_meta(args.split)
    if args.limit:
        meta = meta[:args.limit]
    print(f"{len(meta)} screenshots in split '{args.split}'")
    if not meta:
        raise SystemExit("No screenshots in that split. Check the split column of data/extraction/meta.csv.")

    score_rows, error_rows = [], []
    for method in args.methods.split(","):
        for run in range(1, args.runs + 1):
            for i, m in enumerate(meta, 1):
                path = IMAGES / m["file"]
                gold = primary_gold(load_gold(m["id"])["messages"])
                img, _ = anonymise(path.read_bytes())
                llm.drain_log()
                t0 = time.perf_counter()
                try:
                    pred = [x.model_dump() for x in RUNNERS[method](img, "image/png").messages]
                    valid = 1
                except Exception as e:
                    pred, valid = [], 0
                    print(f"  ! {method} failed on {m['id']}: {str(e)[:120]}")
                latency = (time.perf_counter() - t0) * 1000
                calls = llm.drain_log()
                s = score_screenshot(pred, gold)
                s.update(method=method, run=run, id=m["id"], language=m["language"], theme=m["theme"],
                         app=m["app"], valid=valid, latency_ms=round(latency),
                         cost_usd=sum(c["cost_usd"] for c in calls), f1=round(per_screenshot_f1(s), 4))
                score_rows.append(s)

                if run == 1:  # error log for the error analysis
                    pairs = align(pred, gold)
                    matched_g = {g for g, _, _ in pairs}
                    matched_p = {p for _, p, _ in pairs}
                    for g, p, sim in pairs:
                        g_m, p_m = gold[g], pred[p]
                        if g_m["sender"] != p_m["sender"]:
                            error_rows.append(dict(method=method, id=m["id"], language=m["language"], type="wrong_sender",
                                                   gold=g_m["text"], pred=p_m["text"], cause=""))
                        if (g_m.get("time") or None) != (p_m.get("time") or None):
                            error_rows.append(dict(method=method, id=m["id"], language=m["language"], type="wrong_time",
                                                   gold=f"{g_m.get('time')} | {g_m['text']}",
                                                   pred=f"{p_m.get('time')} | {p_m['text']}", cause=""))
                        if sim < 1.0:
                            error_rows.append(dict(method=method, id=m["id"], language=m["language"], type="text_error",
                                                   gold=g_m["text"], pred=p_m["text"], cause=""))
                    for g in set(range(len(gold))) - matched_g:
                        error_rows.append(dict(method=method, id=m["id"], language=m["language"], type="missed_message",
                                               gold=gold[g]["text"], pred="", cause=""))
                    for p in set(range(len(pred))) - matched_p:
                        error_rows.append(dict(method=method, id=m["id"], language=m["language"], type="extra_message",
                                               gold="", pred=pred[p]["text"], cause=""))
                print(f"[{method} run{run}] {i}/{len(meta)} {m['id']}: F1={s['f1']:.2f} "
                      f"sender={s['sender_ok']}/{s['tp']} {latency:.0f} ms")

    write_csv(RESULTS / "extraction_scores.csv", score_rows)
    write_csv(RESULTS / "extraction_errors.csv", error_rows,
              ["method", "id", "language", "type", "gold", "pred", "cause"])

    # Summary: overall and by subgroup, averaged over runs (mean and std of the run-level metric).
    summary = []
    by = defaultdict(list)
    for r in score_rows:
        for group in ("all", f"language={r['language']}", f"theme={r['theme']}", f"app={r['app']}"):
            by[(r["method"], group, r["run"])].append(r)
    keys = sorted({(m, g) for m, g, _ in by})
    for method, group in keys:
        runs = [aggregate(by[(method, group, run)]) for run in range(1, args.runs + 1) if (method, group, run) in by]
        rows_all = [r for run in range(1, args.runs + 1) for r in by.get((method, group, run), [])]
        lat = sorted(r["latency_ms"] for r in rows_all)
        row = {"method": method, "group": group, "runs": len(runs), "screenshots": runs[0]["screenshots"],
               "gold_messages": runs[0]["gold_messages"]}
        for k in ("precision", "recall", "f1", "cer", "sender_acc", "time_acc", "exact_screenshot_rate"):
            vals = [x[k] for x in runs if x[k] is not None]
            mean = sum(vals) / len(vals) if vals else None
            std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5 if len(vals) > 1 else 0.0
            row[k] = round(mean, 4) if mean is not None else ""
            row[k + "_std"] = round(std, 4) if mean is not None else ""
        row["schema_valid_rate"] = round(sum(r["valid"] for r in rows_all) / len(rows_all), 4)
        row["median_latency_ms"] = lat[len(lat) // 2]
        row["p95_latency_ms"] = lat[min(len(lat) - 1, int(0.95 * len(lat)))]
        row["avg_cost_usd"] = round(sum(r["cost_usd"] for r in rows_all) / len(rows_all), 6)
        summary.append(row)
    write_csv(RESULTS / "extraction_summary.csv", summary)

    # Significance vs baseline on run 1, paired by screenshot.
    sig = []
    first = {(r["method"], r["id"]): r for r in score_rows if r["run"] == 1}
    methods = args.methods.split(",")
    base = "baseline" if "baseline" in methods else methods[0]
    ids = [m["id"] for m in meta]
    for meth in methods:
        if meth == base:
            continue
        for metric, fn in (("f1", lambda r: r["f1"]),
                           ("sender_acc", lambda r: r["sender_ok"] / r["tp"] if r["tp"] else 0.0)):
            a = [fn(first[(base, i)]) for i in ids]
            b = [fn(first[(meth, i)]) for i in ids]
            res = paired_bootstrap(a, b)
            sig.append({"comparison": f"{meth} - {base}", "metric": metric, **{k: round(v, 4) for k, v in res.items()}})
    if sig:
        write_csv(RESULTS / "extraction_significance.csv", sig)

    print("\nOverall results:")
    for row in summary:
        if row["group"] == "all":
            print(json.dumps({k: row[k] for k in ("method", "f1", "cer", "sender_acc", "time_acc",
                                                   "median_latency_ms", "avg_cost_usd")}))
    print(f"\nWrote results to {RESULTS}")


if __name__ == "__main__":
    main()
