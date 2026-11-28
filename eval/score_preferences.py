"""Score the owners' blind preference sheets (C0 'current conversation only' vs C4 'RAG + style profile').

Each owner fills the last column of results/preference_<owner>.csv with A, B or same, WITHOUT opening the _KEY file.
    python eval/score_preferences.py
Reports how often C4 was preferred, and a two-sided sign test (ties left out).
Accepts comma- or tab-separated sheets (Excel 'Unicode Text' / 'Text' saves).
"""
import csv
from math import comb

from common import RESULTS, read_csv, write_csv


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def read_sheet(path):
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    first = text.splitlines()[0] if text else ""
    delim = "\t" if first.count("\t") > first.count(",") else ","
    return list(csv.DictReader(text.splitlines(), delimiter=delim))


def main():
    rows_out, tw, tl, tt = [], 0, 0, 0
    for sheet in sorted(RESULTS.glob("preference_*.csv")):
        owner = sheet.stem.replace("preference_", "")
        if owner.endswith("_KEY") or owner == "summary":
            continue
        key = {r["case"]: r["key"] for r in read_csv(RESULTS / f"preference_{owner}_KEY.csv")}
        w = l = t = 0
        for r in read_sheet(sheet):
            ans = (list(r.values())[-1] or "").strip().upper()
            if ans == "SAME":
                t += 1
                continue
            if ans not in ("A", "B") or r.get("case") not in key:
                continue
            c4 = "A" if key[r["case"]] == "A=C4" else "B"
            w, l = (w + 1, l) if ans == c4 else (w, l + 1)
        rows_out.append({"owner": owner, "c4_preferred": w, "c0_preferred": l, "same": t,
                         "c4_win_rate": round(w / (w + l), 3) if w + l else "", "sign_test_p": sign_test(w, l)})
        tw, tl, tt = tw + w, tl + l, tt + t
    rows_out.append({"owner": "ALL", "c4_preferred": tw, "c0_preferred": tl, "same": tt,
                     "c4_win_rate": round(tw / (tw + tl), 3) if tw + tl else "", "sign_test_p": sign_test(tw, tl)})
    write_csv(RESULTS / "preference_summary.csv", rows_out)
    for r in rows_out:
        print(r)


if __name__ == "__main__":
    main()
