"""Build the research-question dataset from WhatsApp chat exports (temporal split).

Put each participant's exports in data/replies/exports/<owner>/*.txt (Export chat -> Without media) and list
them in data/replies/owners.csv:

    owner,name_in_export,language
    fatima,Fatima Ishtiaq,code_mixed
    maham,Maham,roman_urdu

For every owner, messages are sorted by time. The first 70% of the owner's OWN messages form their style corpus
(data/replies/users/<owner>.txt). Test cases come only from the last 30%: moments where the other person wrote and
the owner replied next. The case keeps the previous 10 messages as context and the owner's real reply as
gold_reply. The first 20% of each owner's cases are 'dev' (prompt checks), the rest 'test'.

    python eval/prepare_reply_data.py --per-owner 15

Other people's names are replaced with 'them' in the output; only use chats where both people agreed.
"""
import argparse
import csv
import json
import random

from common import REPLY_DIR

from app.textinput import parse_lines

CONTEXT = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-owner", type=int, default=15, help="max cases per owner (dev + test)")
    ap.add_argument("--corpus-share", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--corpus-max", type=int, default=400, help="keep the most recent N corpus messages per owner")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    owners = list(csv.DictReader(open(REPLY_DIR / "owners.csv", encoding="utf-8-sig")))
    (REPLY_DIR / "users").mkdir(parents=True, exist_ok=True)
    all_cases = []
    for o in owners:
        folder = REPLY_DIR / "exports" / o["owner"]
        files = sorted(folder.glob("*.txt"))
        if not files:
            print(f"! no exports in {folder}")
            continue
        chats = []
        for f in files:
            rows = [r for r in parse_lines(f.read_text(encoding="utf-8", errors="ignore")) if r["date"] and r["text"]]
            rows = [r for r in rows if "omitted" not in r["text"].lower() and "deleted" not in r["text"].lower()]
            for r in rows:
                r["sender"] = "me" if r["name"].strip().lower() == o["name_in_export"].strip().lower() else "them"
                r["key"] = f"{r['date']} {r['time']}"
            chats.append(rows)
        own = sorted((r for c in chats for r in c if r["sender"] == "me"), key=lambda r: r["key"])
        if len(own) < 30:
            print(f"! {o['owner']}: only {len(own)} own messages - add more exports")
            continue
        cutoff = own[int(len(own) * args.corpus_share)]["key"]
        corpus = [r["text"] for r in own if r["key"] < cutoff]

        cases = []
        for ci, rows in enumerate(chats):
            for i in range(1, len(rows)):
                r, prev = rows[i], rows[i - 1]
                if r["key"] < cutoff or r["sender"] != "me" or prev["sender"] != "them" or len(r["text"]) < 2:
                    continue
                ctx = rows[max(0, i - CONTEXT):i]
                cases.append({"id": f"{o['owner']}-{ci}-{i}", "owner": o["owner"], "language": o.get("language", ""),
                              "messages": [{"sender": c["sender"], "text": c["text"], "time": c["time"]} for c in ctx],
                              "gold_reply": r["text"]})
        rng.shuffle(cases)
        cases = cases[:args.per_owner]
        n_dev = max(1, len(cases) // 5)
        for j, c in enumerate(cases):
            c["split"] = "dev" if j < n_dev else "test"
        gold = {c["gold_reply"] for c in cases}
        corpus = [t for t in corpus if t not in gold][-args.corpus_max:]
        (REPLY_DIR / "users" / f"{o['owner']}.txt").write_text("\n".join(t.replace("\n", " ") for t in corpus) + "\n",
                                                               encoding="utf-8")
        all_cases += cases
        print(f"{o['owner']}: {len(corpus)} corpus messages, {len(cases)} cases "
              f"({sum(c['split'] == 'test' for c in cases)} test)")

    with open(REPLY_DIR / "contexts.jsonl", "w", encoding="utf-8") as f:
        for c in all_cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"wrote {len(all_cases)} cases to data/replies/contexts.jsonl "
          f"({sum(c['split'] == 'test' for c in all_cases)} test)")


if __name__ == "__main__":
    main()
