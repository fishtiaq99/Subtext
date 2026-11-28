"""Experiments that need NO Gemini calls (run any time, free).

    python eval/run_offline.py

A. Is personal style measurable?  A character n-gram classifier is trained on each owner's own messages and tested
   with 5-fold cross-validation. Accuracy well above the majority baseline shows writing style differs between
   people, which supports the authorship metric used in the reply experiment. (Needs 2+ owners.)
B. Does retrieval find better style examples than chance?  For every reply test case, the k past messages
   retrieved for the conversation (local TF-IDF retriever, the one used in run_replies.py) are compared with
   k random past messages: which set is closer to the reply the owner actually wrote (similarity and style
   distance)? Paired bootstrap over cases. This tests the RAG mechanism itself, independent of the LLM.
C. Style profiles per owner (what the C3/C4 conditions give the model).
D. Keyword baselines for tone and commitments are also API-free:
       python eval/run_tone.py --methods lexicon       python eval/run_commitments.py --methods keywords
Writes results/offline_authorship.csv, offline_retrieval.csv, offline_profiles.csv.
"""
import json
import random

from common import REPLY_DIR, RESULTS, write_csv
from metrics import paired_bootstrap

from app import style
from app.replies import build_query
from app.schemas import Conversation
from run_replies import LocalRetriever

K = 5


def main():
    cases = [json.loads(l) for l in open(REPLY_DIR / "contexts.jsonl", encoding="utf-8") if l.strip()]
    owners = sorted({c["owner"] for c in cases})
    corpora = {o: [t for t in (REPLY_DIR / "users" / f"{o}.txt").read_text(encoding="utf-8").splitlines() if t.strip()]
               for o in owners}

    # A. authorship
    if len(owners) >= 2:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        from sklearn.pipeline import make_pipeline

        X = [t for o in owners for t in corpora[o]]
        y = [o for o in owners for _ in corpora[o]]
        model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True),
                              LogisticRegression(max_iter=2000, class_weight="balanced"))
        acc = cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="balanced_accuracy")
        row = {"owners": len(owners), "messages": len(X), "balanced_accuracy_mean": round(acc.mean(), 4),
               "balanced_accuracy_std": round(acc.std(), 4), "chance_level": round(1 / len(owners), 4)}
        write_csv(RESULTS / "offline_authorship.csv", [row])
        print("A. authorship:", row)
    else:
        print("A. authorship: skipped (needs 2+ owners)")

    # B. retrieval vs random examples
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(
        [t for o in owners for t in corpora[o]] + [c["gold_reply"] for c in cases])
    rng = random.Random(0)
    retr = {o: LocalRetriever(corpora[o]) for o in owners}
    rs, rd, ns, nd, detail = [], [], [], [], []
    for c in [c for c in cases if c.get("split", "test") == "test"]:
        o = c["owner"]
        q = build_query(Conversation.model_validate({"messages": c["messages"]}))
        got = retr[o].top(q, K)
        rand = rng.sample(corpora[o], min(K, len(corpora[o])))
        gold = vec.transform([c["gold_reply"]])
        s_r = float(cosine_similarity(vec.transform(got), gold).mean())
        s_n = float(cosine_similarity(vec.transform(rand), gold).mean())
        d_r = style.distance(got, [c["gold_reply"], c["gold_reply"]])
        d_n = style.distance(rand, [c["gold_reply"], c["gold_reply"]])
        rs.append(s_r), ns.append(s_n), rd.append(d_r), nd.append(d_n)
        detail.append({"id": c["id"], "owner": o, "sim_retrieved": round(s_r, 4), "sim_random": round(s_n, 4),
                       "style_dist_retrieved": round(d_r, 4), "style_dist_random": round(d_n, 4)})
    out = []
    if len(rs) >= 5:
        for name, a, b in (("similarity_to_real_reply", ns, rs), ("style_distance_to_real_reply", nd, rd)):
            res = paired_bootstrap(a, b)
            out.append({"metric": name, "cases": len(a), "random_mean": round(sum(a) / len(a), 4),
                        "retrieved_mean": round(sum(b) / len(b), 4),
                        **{k: round(v, 4) for k, v in res.items()}})
        write_csv(RESULTS / "offline_retrieval.csv", out)
        write_csv(RESULTS / "offline_retrieval_detail.csv", detail)
    for r in out:
        print("B. retrieval:", r)

    # C. profiles
    prof = []
    for o in owners:
        p = style.profile(corpora[o])
        prof.append({"owner": o, "messages": p["messages"], "typical_words": f"{p['typical_range_words'][0]}-{p['typical_range_words'][1]}",
                     "language": p["language"], "roman_urdu_share": p["roman_urdu_share"], "formality": p["formality"],
                     "starts_lowercase": p["starts_lowercase_share"], "ends_full_stop": p["ends_with_full_stop_share"],
                     "emoji_per_word": p["emoji_per_word"], "favourite_emojis": " ".join(p["favourite_emojis"])})
    write_csv(RESULTS / "offline_profiles.csv", prof)
    for p in prof:
        print("C. profile:", p)


if __name__ == "__main__":
    main()
