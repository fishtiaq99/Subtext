"""Writing-style profile, computed in plain code from the user's own messages.

The profile is used two ways: as text in the reply prompt (conditions C3/C4 of the research question), and as a
feature vector for measuring how close a generated reply is to the user's style (eval/run_replies.py).
"""
import math
import re
from collections import Counter

ROMAN_URDU = set("""hai hain ho ka ki ke ko se main mein mai me tum tu ap aap yaar yar kya kia nahi nai nhi na haan han
acha accha achha theek thik kar karo karna kr krna raha rahi rahe hua hui gaya gayi tha thi bhi bas abhi kal aaj jaldi
phir fir sab kuch kuchh kyun kyu kab kahan kaise wala wali mujhe tujhe hum humein unhe usko isko ye yeh woh wo
koi kisi apna apni apne bohat bahut boht zyada thora thoda thori sahi chalo chal dekho dekh batao bata bolo
inshallah inshaallah mashallah allah jee ji bhai behen""".split())
FORMAL_MARKERS = set("aap ap please kindly regards sir madam jee ji shukriya thank thanks appreciate would could".split())
INFORMAL_MARKERS = set("tu tum yaar yar bro lol haha hahaha bc oye abey abay chal chalo dude".split())
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
WORD_RE = re.compile(r"[A-Za-z']+")

FEATURE_NAMES = ["log_words", "emoji_rate", "roman_urdu_share", "capital_share", "exclaim_rate", "question_rate",
                 "ends_with_period", "ellipsis_rate", "formality"]


def features(text: str) -> list[float]:
    words = [w.lower() for w in WORD_RE.findall(text or "")]
    n = max(1, len((text or "").split()))
    letters = [c for c in text if c.isalpha()]
    formal = sum(w in FORMAL_MARKERS for w in words)
    informal = sum(w in INFORMAL_MARKERS for w in words)
    return [
        math.log1p(len((text or "").split())),
        len(EMOJI_RE.findall(text or "")) / n,
        sum(w in ROMAN_URDU for w in words) / max(1, len(words)),
        sum(c.isupper() for c in letters) / max(1, len(letters)),
        (text or "").count("!") / n,
        (text or "").count("?") / n,
        1.0 if (text or "").rstrip().endswith(".") and not (text or "").rstrip().endswith("..") else 0.0,
        (text or "").count("..") / n,
        (formal - informal) / max(1, formal + informal) if (formal + informal) else 0.0,
    ]


def centroid(vectors):
    return [sum(v[i] for v in vectors) / len(vectors) for i in range(len(vectors[0]))]


def spread(vectors, c):
    return [max(0.05, (sum((v[i] - c[i]) ** 2 for v in vectors) / len(vectors)) ** 0.5) for i in range(len(c))]


def distance(texts: list[str], corpus: list[str]) -> float:
    """Mean standardised distance between texts and a corpus on the style features (lower = closer)."""
    fc = [features(t) for t in corpus]
    c, sd = centroid(fc), spread(fc, centroid(fc))
    f = centroid([features(t) for t in texts])
    return sum(min(abs(a - b) / s, 5.0) for a, b, s in zip(f, c, sd)) / len(f)  # capped: no single habit dominates


def profile(texts: list[str]) -> dict:
    texts = [t for t in texts if t and t.strip()]
    if not texts:
        return {"messages": 0}
    lengths = sorted(len(t.split()) for t in texts)
    words = [w.lower() for t in texts for w in WORD_RE.findall(t)]
    emojis = Counter(e for t in texts for e in EMOJI_RE.findall(t))
    first_words = Counter(t.split()[0].lower().strip(",.!?") for t in texts if t.split())
    f = centroid([features(t) for t in texts])
    ru = f[2]
    lowercase_start = sum(1 for t in texts if t[:1].islower()) / len(texts)
    return {
        "messages": len(texts),
        "median_words": lengths[len(lengths) // 2],
        "typical_range_words": [lengths[len(lengths) // 4], lengths[(3 * len(lengths)) // 4]],
        "language": "mostly Roman Urdu" if ru > 0.45 else ("mixed Roman Urdu and English" if ru > 0.15 else "mostly English"),
        "roman_urdu_share": round(ru, 2),
        "starts_lowercase_share": round(lowercase_start, 2),
        "ends_with_full_stop_share": round(f[6], 2),
        "exclamations_per_word": round(f[4], 3),
        "questions_per_word": round(f[5], 3),
        "uses_ellipsis": f[7] > 0.01,
        "emoji_per_word": round(f[1], 3),
        "favourite_emojis": [e for e, _ in emojis.most_common(4)],
        "formality": "formal" if f[8] > 0.3 else ("informal" if f[8] < -0.3 else "neutral"),
        "common_openers": [w for w, c in first_words.most_common(6) if c > 1][:5],
        "common_words": [w for w, c in Counter(w for w in words if w in ROMAN_URDU or len(w) > 3).most_common(12)][:10],
    }


def describe(p: dict) -> str:
    """Turn a profile into instructions for the reply prompt."""
    if not p or not p.get("messages"):
        return ""
    lo, hi = p["typical_range_words"]
    parts = [
        f"- Length: usually {lo}-{hi} words (median {p['median_words']}).",
        f"- Language: {p['language']} (Roman Urdu share {p['roman_urdu_share']}).",
        f"- Starts messages in lowercase {int(p['starts_lowercase_share'] * 100)}% of the time; ends with a full "
        f"stop {int(p['ends_with_full_stop_share'] * 100)}% of the time.",
        f"- Formality: {p['formality']}.",
        "- Emoji: " + (", ".join(p["favourite_emojis"]) + f" (about {p['emoji_per_word']} per word)"
                       if p["favourite_emojis"] else "rarely uses emoji") + ".",
    ]
    if p["uses_ellipsis"]:
        parts.append("- Often uses '...'.")
    if p["common_openers"]:
        parts.append("- Often starts with: " + ", ".join(p["common_openers"]) + ".")
    if p["common_words"]:
        parts.append("- Frequent words: " + ", ".join(p["common_words"]) + ".")
    return "\n".join(parts)
