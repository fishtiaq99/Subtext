"""Retrieval evaluation (no API calls): which retriever finds the owner's own reply to a context?

Task. From the CORPUS period of each owner's chat exports (the oldest 70% of their messages, the same messages the
product retrieves from), every place where the other person wrote and the owner replied becomes a query:
  query    = the last 3 messages before the reply (exactly what the product sends to the retriever, build_query)
  index    = all of the owner's corpus messages
  relevant = the reply the owner actually sent (any identical copy of it in the index counts as relevant)
A good retriever ranks the owner's real reply high. Metrics: Recall@1/5/10, MRR, nDCG@10.

Alternatives compared: random, most recent messages, BM25 (words), TF-IDF (words), TF-IDF character n-grams 2-4
(the retriever used in the reply experiment) and, with --gemini, Gemini embeddings (768-d, the product's retriever;
uses the embedding quota). Repeated over 3 random query samples (--splits); mean and standard deviation reported.

    python eval/run_retrieval.py                  # all owners in data/replies/owners.csv
    python eval/run_retrieval.py --gemini         # also Gemini embeddings (about 1 embedding call per message)
    python eval/run_retrieval.py --selftest       # tiny synthetic check used by CI
Writes results/retrieval_metrics.csv (mean/std) and results/retrieval_by_split.csv.
"""
import argparse
import csv
import math
import random
import re
import statistics as st

from common import REPLY_DIR, RESULTS, write_csv

KS = (1, 5, 10)


def _tok(t):
    return re.findall(r"\w+", (t or "").lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [_tok(d) for d in docs]
        self.n = len(docs)
        self.avg = sum(len(d) for d in self.docs) / max(1, self.n)
        df = {}
        for d in self.docs:
            for w in set(d):
                df[w] = df.get(w, 0) + 1
        self.idf = {w: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.k1, self.b = k1, b

    def scores(self, q):
        qs = _tok(q)
        out = []
        for d in self.docs:
            s, L = 0.0, len(d)
            for w in qs:
                f = d.count(w)
                if f:
                    s += self.idf.get(w, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out.append(s)
        return out


def make_retrievers(index, use_gemini=False):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    n = len(index)
    r = {}
    rng = random.Random(0)
    r["random"] = lambda q: rng.sample(range(n), n)
    r["recent"] = lambda q: list(range(n - 1, -1, -1))
    bm = BM25(index)
    r["bm25_words"] = lambda q: sorted(range(n), key=lambda i: -s[i]) if (s := bm.scores(q)) else []
    wv = TfidfVectorizer(analyzer="word", token_pattern=r"\w+", sublinear_tf=True).fit(index)
    wm = wv.transform(index)
    r["tfidf_words"] = lambda q: list(cosine_similarity(wv.transform([q]), wm)[0].argsort()[::-1])
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(index)
    cm = cv.transform(index)
    r["tfidf_char_2_4"] = lambda q: list(cosine_similarity(cv.transform([q]), cm)[0].argsort()[::-1])
    if use_gemini:
        import numpy as np
        from llm_cache import install
        from app import llm
        install()
        E = np.array(llm.embed(index))
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9

        def gem(q):
            v = np.array(llm.embed([q], task="RETRIEVAL_QUERY")[0])
            v /= np.linalg.norm(v) + 1e-9
            return list((E @ v).argsort()[::-1])
        r["gemini_embedding_768"] = gem
    return r


def evaluate(queries, index, retrievers):
    norm = lambda t: re.sub(r"\s+", " ", t.strip().lower())
    pos = {}
    for i, t in enumerate(index):
        pos.setdefault(norm(t), set()).add(i)
    rows = {}
    for name, fn in retrievers.items():
        rec = {k: 0 for k in KS}
        mrr = ndcg = 0.0
        for q, gold in queries:
            rel = pos.get(norm(gold), set())
            ranked = fn(q)
            rank = next((j + 1 for j, i in enumerate(ranked) if i in rel), None)
            for k in KS:
                rec[k] += bool(rank and rank <= k)
            mrr += 1 / rank if rank else 0
            ndcg += 1 / math.log2(rank + 1) if rank and rank <= 10 else 0
        n = max(1, len(queries))
        rows[name] = {**{f"recall@{k}": rec[k] / n for k in KS}, "mrr": mrr / n, "ndcg@10": ndcg / n}
    return rows


def load_pairs(corpus_share=0.7):
    from app.textinput import parse_lines
    owners = list(csv.DictReader(open(REPLY_DIR / "owners.csv", encoding="utf-8-sig")))
    out = {}
    for o in owners:
        files = sorted((REPLY_DIR / "exports" / o["owner"]).glob("*.txt"))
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
            continue
        cutoff = own[int(len(own) * corpus_share)]["key"]
        index = [r["text"].replace("\n", " ") for r in own if r["key"] < cutoff]
        pairs = []
        for rows in chats:
            for i in range(1, len(rows)):
                r, prev = rows[i], rows[i - 1]
                if r["key"] >= cutoff or r["sender"] != "me" or prev["sender"] != "them" or len(r["text"]) < 3:
                    continue
                q = "\n".join(x["text"] for x in rows[max(0, i - 3):i])
                pairs.append((q, r["text"].replace("\n", " ")))
        out[o["owner"]] = (index, pairs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=3)
    ap.add_argument("--queries", type=int, default=200, help="queries sampled per split and owner")
    ap.add_argument("--gemini", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        index = ["kal class hai", "haan main aa rahi hun", "ok bye", "notes bhej do", "lol sahi"]
        res = evaluate([("kal class hai kya?", "kal class hai"), ("notes?", "notes bhej do")], index,
                       make_retrievers(index))
        assert res["tfidf_char_2_4"]["recall@1"] == 1.0, res
        print("selftest ok:", {k: round(v["mrr"], 2) for k, v in res.items()})
        return
    data = load_pairs()
    if not data:
        raise SystemExit("No owners with exports found (data/replies/owners.csv + data/replies/exports/<owner>/).")
    by_split = []
    for owner, (index, pairs) in data.items():
        retr = make_retrievers(index, a.gemini)
        print(f"{owner}: {len(index)} indexed messages, {len(pairs)} context->reply pairs")
        for s in range(a.splits):
            qs = random.Random(s).sample(pairs, min(a.queries, len(pairs)))
            for name, m in evaluate(qs, index, retr).items():
                by_split.append({"owner": owner, "split": s, "retriever": name, "queries": len(qs),
                                 **{k: round(v, 4) for k, v in m.items()}})
    write_csv(RESULTS / "retrieval_by_split.csv", by_split)
    summ = []
    metrics = [f"recall@{k}" for k in KS] + ["mrr", "ndcg@10"]
    for name in dict.fromkeys(r["retriever"] for r in by_split):
        rs = [r for r in by_split if r["retriever"] == name]
        row = {"retriever": name, "splits": len(rs), "queries_per_split": rs[0]["queries"]}
        for m in metrics:
            vals = [r[m] for r in rs]
            row[f"{m}_mean"] = round(st.mean(vals), 4)
            row[f"{m}_std"] = round(st.pstdev(vals), 4)
        summ.append(row)
    write_csv(RESULTS / "retrieval_metrics.csv", summ)
    for r in summ:
        print(r["retriever"], {m: f"{r[m + '_mean']:.3f}±{r[m + '_std']:.3f}" for m in metrics})


if __name__ == "__main__":
    main()
