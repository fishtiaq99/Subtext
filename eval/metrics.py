"""Metrics for extraction (message alignment, CER, sender and time accuracy) and simple statistics."""
import random
import re
import unicodedata

MATCH_THRESHOLD = 0.8


def norm(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").lower()
    return re.sub(r"\s+", " ", t).strip()


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similarity(a: str, b: str) -> float:
    a, b = norm(a), norm(b)
    if not a and not b:
        return 1.0
    return 1 - levenshtein(a, b) / max(len(a), len(b))


def _key(m: dict) -> str:
    return m.get("text") or f"[{m.get('media') or 'media'}]"


def align(pred: list[dict], gold: list[dict], threshold: float = MATCH_THRESHOLD):
    """Monotonic greedy alignment: each gold message (in order) takes the most similar unused
    predicted message that comes after the previous match. Returns list of (gold_i, pred_j, sim)."""
    pairs, start = [], 0
    for gi, g in enumerate(gold):
        best, best_j = 0.0, None
        for pj in range(start, len(pred)):
            s = similarity(_key(g), _key(pred[pj]))
            if s > best:
                best, best_j = s, pj
        if best_j is not None and best >= threshold:
            pairs.append((gi, best_j, best))
            start = best_j + 1
    return pairs


def score_screenshot(pred: list[dict], gold: list[dict]) -> dict:
    pairs = align(pred, gold)
    edits = sum(levenshtein(norm(_key(gold[g])), norm(_key(pred[p]))) for g, p, _ in pairs)
    chars = sum(len(norm(_key(gold[g]))) for g, _, _ in pairs)
    sender_ok = sum(gold[g]["sender"] == pred[p]["sender"] for g, p, _ in pairs)
    time_pairs = [(g, p) for g, p, _ in pairs if gold[g].get("time") or pred[p].get("time")]
    time_ok = sum((gold[g].get("time") or None) == (pred[p].get("time") or None) for g, p in time_pairs)
    exact = (len(pairs) == len(gold) == len(pred) and
             all(norm(_key(gold[g])) == norm(_key(pred[p])) and gold[g]["sender"] == pred[p]["sender"]
                 for g, p, _ in pairs))
    return {"n_gold": len(gold), "n_pred": len(pred), "tp": len(pairs), "edits": edits, "chars": chars,
            "sender_ok": sender_ok, "time_ok": time_ok, "time_n": len(time_pairs), "exact": int(exact)}


def aggregate(rows: list[dict]) -> dict:
    """Micro-averaged metrics over many screenshot scores (rows from score_screenshot)."""
    s = lambda k: sum(r[k] for r in rows)
    tp, ng, npred = s("tp"), s("n_gold"), s("n_pred")
    p = tp / npred if npred else 0.0
    r = tp / ng if ng else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"screenshots": len(rows), "gold_messages": ng, "precision": p, "recall": r, "f1": f1,
            "cer": s("edits") / s("chars") if s("chars") else None,
            "sender_acc": s("sender_ok") / tp if tp else None,
            "time_acc": s("time_ok") / s("time_n") if s("time_n") else None,
            "exact_screenshot_rate": s("exact") / len(rows) if rows else None}


def per_screenshot_f1(row: dict) -> float:
    p = row["tp"] / row["n_pred"] if row["n_pred"] else 0.0
    r = row["tp"] / row["n_gold"] if row["n_gold"] else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def paired_bootstrap(a: list[float], b: list[float], iters: int = 5000, seed: int = 0) -> dict:
    """Difference mean(b) - mean(a) with a 95% CI, resampling screenshots with replacement."""
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
    diffs.sort()
    return {"diff": sum(b[i] - a[i] for i in range(n)) / n, "ci_low": diffs[int(0.025 * iters)],
            "ci_high": diffs[int(0.975 * iters)],
            "p_value_one_sided": sum(d <= 0 for d in diffs) / iters}


def cohen_kappa(a: list, b: list) -> float:
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def percentile(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    f, c = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)
