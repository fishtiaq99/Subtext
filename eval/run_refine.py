"""Reply refinement evaluation: does the rewrite follow the instruction and keep the meaning?

    python eval/run_refine.py --n 50
Takes generated replies from results/replies_scores.csv (run run_replies.py first) and pairs each with one of the
instructions below, giving N pairs. Checks:
  deterministic: 'shorter' -> fewer words; 'more formal' -> higher formality feature
  LLM judge:     instruction followed (yes/no) and meaning kept (1-5)
Writes results/refine_scores.csv (check 20 rows by hand in the human_* columns) and results/refine_summary.csv.
"""
import argparse
import json
import random

from common import REPLY_DIR, RESULTS, read_csv, write_csv

from app import llm, style
from app.replies import refine
from app.schemas import Conversation

INSTRUCTIONS = ["Make it shorter", "Make it more formal", "Make it friendlier", "Make it more direct",
                "Add a polite apology", "Write it in English"]
JUDGE = """Original reply: {a}
Instruction: {i}
Rewritten reply: {b}
Did the rewrite follow the instruction, and does it keep the original meaning (no new facts or promises)?
Return JSON {{"followed": true/false, "meaning": 1-5}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    args = ap.parse_args()
    rng = random.Random(0)
    cases = {json.loads(l)["id"]: json.loads(l) for l in open(REPLY_DIR / "contexts.jsonl", encoding="utf-8") if l.strip()}
    pool = [(r["id"], t) for r in read_csv(RESULTS / "replies_scores.csv") for t in r["replies"].split(" || ") if t]
    rng.shuffle(pool)
    out = []
    for n, (cid, reply) in enumerate(pool[:args.n]):
        instr = INSTRUCTIONS[n % len(INSTRUCTIONS)]
        conv = Conversation.model_validate({"messages": cases[cid]["messages"]})
        new = refine(conv, reply, instr)
        j = llm.generate_json("judge", [JUDGE.format(a=json.dumps(reply, ensure_ascii=False), i=instr,
                                                     b=json.dumps(new, ensure_ascii=False))])
        det = ""
        if "shorter" in instr:
            det = len(new.split()) < len(reply.split())
        elif "formal" in instr:
            det = style.features(new)[8] > style.features(reply)[8]
        out.append({"case": cid, "instruction": instr, "original": reply, "refined": new,
                    "judge_followed": bool(j.get("followed")), "judge_meaning": j.get("meaning"),
                    "rule_check": det, "human_followed": "", "human_meaning": ""})
        print(n + 1, instr)
    write_csv(RESULTS / "refine_scores.csv", out)
    summary = []
    for instr in INSTRUCTIONS + ["ALL"]:
        rs = [r for r in out if instr == "ALL" or r["instruction"] == instr]
        if not rs:
            continue
        rule = [r["rule_check"] for r in rs if r["rule_check"] != ""]
        meaning = [float(r["judge_meaning"]) for r in rs if isinstance(r["judge_meaning"], (int, float))]
        summary.append({"instruction": instr, "n": len(rs),
                        "followed_rate": round(sum(r["judge_followed"] for r in rs) / len(rs), 3),
                        "meaning_kept_mean": round(sum(meaning) / len(meaning), 2) if meaning else "",
                        "rule_check_pass": round(sum(rule) / len(rule), 3) if rule else ""})
    write_csv(RESULTS / "refine_summary.csv", summary)
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
