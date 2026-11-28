r"""Merge the two annotators' copies of a labelling sheet (so you can label at the same time, separately).

    python eval/merge_labels.py tone data\tone\labels_fatima.csv data\tone\labels_maham.csv
    python eval/merge_labels.py commitments data\commitments\labels_fatima.csv data\commitments\labels_maham.csv

Takes label_a from the first file and label_b from the second (whichever column each person filled in),
matched by row_id, and writes data/<task>/labels.csv. Then run: python eval/agreement.py <task>
"""
import sys

from common import DATA, read_csv, write_csv


def pick(r):
    return (r.get("label_a") or r.get("label_b") or r.get("label") or "").strip().lower()


def main():
    task, fa, fb = sys.argv[1], sys.argv[2], sys.argv[3]
    a, b = read_csv(fa), {r["row_id"]: r for r in read_csv(fb)}
    out, missing = [], 0
    for r in a:
        r = dict(r)
        r["label_a"] = pick(r)
        r["label_b"] = pick(b[r["row_id"]]) if r["row_id"] in b else ""
        missing += not r["label_b"]
        r["label"] = ""
        out.append(r)
    write_csv(DATA / task / "labels.csv", out)
    print(f"merged {len(out)} rows into data/{task}/labels.csv ({missing} rows have no second label)")


if __name__ == "__main__":
    main()
