"""Sheets for the two human raters (Fatima = rater 1, Maham = rater 2) and their scoring.

1) Reply quality (rubric D6: generated text rated by two people, agreement reported)
    python eval/human_sheets.py replies-make       -> results/human/replies_rater1.csv, replies_rater2.csv (+ _KEY)
   Each rater fills, for every row and WITHOUT talking to the other rater:
       style_1to5        how much it sounds like the owner (1 = not at all, 5 = exactly)
       appropriate_1to5  is it a sensible, suitable reply to the last messages (1 = no, 5 = fully)
       invented_y_n      y if it states a fact, time, place or promise the chat does not support
    python eval/human_sheets.py replies-score      -> results/human_eval_summary.csv, human_eval_agreement.csv

2) Second annotator for tone and commitment labels (rubric D1/D6: labels by two people, kappa reported)
    python eval/human_sheets.py labels-make        -> data/<task>/labels_rater1.csv (AI draft shown, review it)
                                                      data/<task>/labels_rater2.csv (blank, label blind)
    python eval/human_sheets.py labels-merge       -> label_a = rater 1, label_b = rater 2, label = rater 1 (gold);
                                                      then run eval/agreement.py tone / commitments for kappa
Sheets can be saved by Excel as CSV UTF-8, CSV or Unicode text: all are read.
"""
import csv
import json
import random
import sys
from math import comb

from common import DATA, REPLY_DIR, RESULTS, read_csv, write_csv
from metrics import cohen_kappa

HUMAN = RESULTS / "human"
CRIT = ["style_1to5", "appropriate_1to5"]


def read_any(path):
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    first = text.splitlines()[0] if text else ""
    return list(csv.DictReader(text.splitlines(), delimiter="\t" if first.count("\t") > first.count(",") else ","))


def replies_make(n_cases=25):
    HUMAN.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read_csv(RESULTS / "replies_scores.csv") if str(r["seed"]) == "0"]
    cases = {json.loads(l)["id"]: json.loads(l) for l in open(REPLY_DIR / "contexts.jsonl", encoding="utf-8") if l.strip()}
    by = {}
    for r in rows:
        by.setdefault(r["id"], {})[r["mode"]] = r
    ids = sorted(i for i, d in by.items() if "none" in d and "rag_profile" in d)
    random.Random(11).shuffle(ids)
    items = []
    for cid in ids[:n_cases]:
        conv = " / ".join(f"{'Owner' if m['sender'] == 'me' else 'Them'}: {m['text']}" for m in cases[cid]["messages"][-5:])
        for mode in ("none", "rag_profile"):
            items.append({"case": cid, "mode": mode, "conversation": conv,
                          "reply": by[cid][mode]["replies"].split(" || ")[0]})
    random.Random(12).shuffle(items)
    sheet, key = [], []
    for i, it in enumerate(items, 1):
        sheet.append({"item": i, "conversation": it["conversation"], "reply": it["reply"],
                      "style_1to5": "", "appropriate_1to5": "", "invented_y_n": ""})
        key.append({"item": i, "case": it["case"], "mode": it["mode"]})
    for r in (1, 2):
        write_csv(HUMAN / f"replies_rater{r}.csv", sheet)
    write_csv(HUMAN / "replies_KEY.csv", key)
    print(f"wrote {len(sheet)} items to results/human/replies_rater1.csv and replies_rater2.csv")


def qwk(a, b, lo=1, hi=5):
    k = hi - lo + 1
    import itertools
    O = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        O[x - lo][y - lo] += 1
    n = len(a)
    ra = [sum(O[i]) for i in range(k)]
    cb = [sum(O[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i, j in itertools.product(range(k), range(k)):
        w = (i - j) ** 2 / (k - 1) ** 2
        num += w * O[i][j]
        den += w * ra[i] * cb[j] / n
    return 1 - num / den if den else 1.0


def spearman(a, b):
    def rank(v):
        s = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and v[s[j + 1]] == v[s[i]]:
                j += 1
            for t in range(i, j + 1):
                r[s[t]] = (i + j) / 2 + 1
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** .5
    vb = sum((y - mb) ** 2 for y in rb) ** .5
    return cov / (va * vb) if va and vb else 0.0


def sign_test(w, l):
    n = w + l
    if not n:
        return None
    k = min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def replies_score():
    key = {r["item"]: r for r in read_csv(HUMAN / "replies_KEY.csv")}
    raters = [read_any(HUMAN / f"replies_rater{r}.csv") for r in (1, 2)]
    vals = {}
    for ri, rows in enumerate(raters):
        for r in rows:
            try:
                vals.setdefault(r["item"], {})[ri] = {c: int(float(r[c])) for c in CRIT} | \
                                                     {"inv": (r.get("invented_y_n") or "").strip().lower()[:1] == "y"}
            except (ValueError, KeyError, TypeError):
                continue
    both = [i for i, d in vals.items() if 0 in d and 1 in d]
    if not both:
        raise SystemExit("No items rated by both raters yet.")
    agree = []
    for c in CRIT:
        a = [vals[i][0][c] for i in both]
        b = [vals[i][1][c] for i in both]
        agree.append({"criterion": c, "items": len(both), "quadratic_weighted_kappa": round(qwk(a, b), 3),
                      "spearman": round(spearman(a, b), 3),
                      "exact_agreement": round(sum(x == y for x, y in zip(a, b)) / len(both), 3),
                      "within_1": round(sum(abs(x - y) <= 1 for x, y in zip(a, b)) / len(both), 3)})
    ia = [vals[i][0]["inv"] for i in both]
    ib = [vals[i][1]["inv"] for i in both]
    agree.append({"criterion": "invented_y_n", "items": len(both), "quadratic_weighted_kappa": "",
                  "spearman": "", "exact_agreement": round(sum(x == y for x, y in zip(ia, ib)) / len(both), 3),
                  "within_1": "", "cohen_kappa": round(cohen_kappa(ia, ib), 3)})
    write_csv(RESULTS / "human_eval_agreement.csv", agree,
              fields=["criterion", "items", "quadratic_weighted_kappa", "spearman", "exact_agreement", "within_1", "cohen_kappa"])
    summ = []
    per_case = {}
    for mode in ("none", "rag_profile"):
        its = [i for i in both if key[i]["mode"] == mode]
        row = {"condition": mode, "items": len(its)}
        for c in CRIT:
            row[c + "_mean"] = round(sum((vals[i][0][c] + vals[i][1][c]) / 2 for i in its) / len(its), 3)
        row["invented_rate"] = round(sum(vals[i][0]["inv"] or vals[i][1]["inv"] for i in its) / len(its), 3)
        summ.append(row)
        for i in its:
            per_case.setdefault(key[i]["case"], {})[mode] = {c: (vals[i][0][c] + vals[i][1][c]) / 2 for c in CRIT}
    for c in CRIT:
        w = sum(1 for d in per_case.values() if len(d) == 2 and d["rag_profile"][c] > d["none"][c])
        l = sum(1 for d in per_case.values() if len(d) == 2 and d["rag_profile"][c] < d["none"][c])
        summ.append({"condition": f"C4 vs C0 on {c}", "items": w + l, f"{c}_mean": f"C4 better {w}, C0 better {l}",
                     "invented_rate": f"sign test p={sign_test(w, l)}"})
    write_csv(RESULTS / "human_eval_summary.csv", summ,
              fields=["condition", "items", "style_1to5_mean", "appropriate_1to5_mean", "invented_rate"])
    for r in agree + summ:
        print(r)


def labels_make():
    for task in ("tone", "commitments"):
        rows = [r for r in read_csv(DATA / task / "labels.csv") if r.get("split") == "test"]
        base = ["row_id", "sender", "context", "text"]
        r1 = [{**{k: r.get(k, "") for k in base}, "ai_draft": r.get("label") or r.get("label_a", ""),
               "label": r.get("label") or r.get("label_a", "")} for r in rows]
        r2 = [{**{k: r.get(k, "") for k in base}, "label": ""} for r in rows]
        write_csv(DATA / task / "labels_rater1.csv", r1)
        write_csv(DATA / task / "labels_rater2.csv", r2)
        print(f"{task}: {len(rows)} test rows -> labels_rater1.csv (review the label column), labels_rater2.csv (blank)")


def labels_merge():
    for task in ("tone", "commitments"):
        path = DATA / task / "labels.csv"
        rows = read_csv(path)
        r1 = {r["row_id"]: (r.get("label") or "").strip().lower() for r in read_any(DATA / task / "labels_rater1.csv")}
        r2 = {r["row_id"]: (r.get("label") or "").strip().lower() for r in read_any(DATA / task / "labels_rater2.csv")}
        n = 0
        for r in rows:
            if r["row_id"] in r1 and r1[r["row_id"]]:
                r["label_a"] = r1[r["row_id"]]
                r["label"] = r1[r["row_id"]]
            if r["row_id"] in r2 and r2[r["row_id"]]:
                r["label_b"] = r2[r["row_id"]]
                n += 1
        write_csv(path.with_name("labels_merged_backup.csv"), read_csv(path))
        write_csv(path, rows)
        print(f"{task}: merged; {n} rows have a second label. Now run: python eval/agreement.py {task}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"replies-make": replies_make, "replies-score": replies_score, "labels-make": labels_make,
     "labels-merge": labels_merge}.get(cmd, lambda: print(__doc__))()
