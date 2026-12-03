"""Build the extraction test set (rubric D1): 100 WhatsApp-style screenshots rendered from REAL exported chat
messages, so the gold transcript is known exactly.

Why rendered: the 60 hand-collected screenshots of Assignment 3 were lost, and labelling 100 new real
screenshots by hand was not possible in the time available. The text, language mix, message lengths and turn
patterns are real (from data/replies/exports); only the image is rendered. To include difficult cases, part of
the set is made harder on purpose:
    dark theme (50%), JPEG compression (q=35), slight blur, a long wrapped message, a top message cut off by the
    screen edge (marked visibility="partial" in the gold file and left out of scoring), 12-hour times.
Emoji are removed before rendering (the fonts used cannot draw them; gold and image stay consistent).
This is a limitation stated in the paper: results on rendered images are an upper bound for real screenshots.

    python eval/make_extraction_set.py --n 100
    python eval/run_extraction.py --methods baseline,ocr_llm,vlm --split test
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from common import GOLD, IMAGES, META, REPLY_DIR

THEMES = {"light": dict(bg="#efe7de", me="#d9fdd3", them="#ffffff", text="#111111", meta="#667781", head="#008069"),
          "dark": dict(bg="#0b141a", me="#005c4b", them="#202c33", text="#e9edef", meta="#8696a0", head="#202c33")}
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200d]+")


def font(size):
    for p in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def to12(t):
    h, m = map(int, t.split(":"))
    return f"{(h % 12) or 12}:{m:02d} {'pm' if h >= 12 else 'am'}"


def wrap(d, text, f, width):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) <= width:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


def render(msgs, theme, path, cut_top=False, blur=False, jpeg=False):
    W, H = 1080, 2200
    c = THEMES[theme]
    img = Image.new("RGB", (W, H), c["bg"])
    d = ImageDraw.Draw(img)
    f, fm, fh = font(40), font(28), font(44)
    y = 230 - (90 if cut_top else 0)
    for m in msgs:
        lines = wrap(d, m["text"], f, 700)
        tw = max(d.textlength(l, font=f) for l in lines)
        bw = min(int(tw) + 210, 960)
        bh = 52 * len(lines) + 70
        x0 = W - 40 - bw if m["sender"] == "me" else 40
        d.rounded_rectangle((x0, y, x0 + bw, y + bh), radius=24, fill=c[m["sender"]])
        for i, l in enumerate(lines):
            d.text((x0 + 30, y + 18 + 52 * i), l, font=f, fill=c["text"])
        d.text((x0 + bw - 150, y + bh - 44), to12(m["time"]), font=fm, fill=c["meta"])
        y += bh + 26
    d.rectangle((0, 0, W, 200), fill=c["head"])           # header drawn last: it hides a cut-off top message
    d.text((140, 90), "Contact", font=fh, fill="#ffffff")
    d.rectangle((0, H - 140, W, H), fill=c["head"] if theme == "dark" else "#f0f2f5")
    img = img.crop((0, 0, W, min(H, y + 200)))
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(1.2))
    if jpeg:
        path = path.with_suffix(".jpg")
        img.save(path, quality=35)
    else:
        img.save(path)
    return path.name


def load_chats():
    from app.textinput import parse_lines
    owners = list(csv.DictReader(open(REPLY_DIR / "owners.csv", encoding="utf-8-sig")))
    chats = []
    for o in owners:
        for f in sorted((REPLY_DIR / "exports" / o["owner"]).glob("*.txt")):
            rows = [r for r in parse_lines(f.read_text(encoding="utf-8", errors="ignore")) if r["date"] and r["text"]]
            out = []
            for r in rows:
                t = _EMOJI.sub("", r["text"]).replace("\n", " ").strip()
                if not t or "omitted" in t.lower() or "deleted" in t.lower() or "http" in t or re.search(r"\d{7,}", t):
                    continue
                out.append({"sender": "me" if r["name"].strip().lower() == o["name_in_export"].strip().lower() else "them",
                            "text": t[:300], "time": r["time"][:5] if r.get("time") else "12:00"})
            if len(out) > 20:
                chats.append(out)
    return chats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    rng = random.Random(2026)
    chats = load_chats()
    if not chats:
        raise SystemExit("No exports found in data/replies/exports/<owner>/ (see data/replies/owners.csv).")
    IMAGES.mkdir(parents=True, exist_ok=True)
    GOLD.mkdir(parents=True, exist_ok=True)
    meta = list(csv.DictReader(open(META, encoding="utf-8-sig"))) if META.exists() else []
    meta = [m for m in meta if not m["id"].startswith("rx_")]
    for i in range(a.n):
        chat = rng.choice(chats)
        k = rng.randint(5, 8)
        start = rng.randrange(0, len(chat) - k)
        msgs = [dict(m) for m in chat[start:start + k]]
        for m in msgs:
            if not re.match(r"^\d{1,2}:\d{2}$", m["time"]):
                m["time"] = "12:00"
        theme = "dark" if i % 2 else "light"
        hard = {"cut_top": i % 5 == 1, "blur": i % 7 == 3, "jpeg": i % 4 == 2}
        if i % 6 == 5:  # one long message
            msgs[rng.randrange(len(msgs))]["text"] = " ".join(m["text"] for m in msgs)[:280]
        sid = f"rx_{i + 1:03d}"
        fname = render(msgs, theme, IMAGES / f"{sid}.png", **hard)
        gold = [dict(m) for m in msgs]
        if hard["cut_top"]:
            gold[0]["visibility"] = "partial"
        (GOLD / f"{sid}.json").write_text(json.dumps({"messages": gold}, ensure_ascii=False, indent=1), encoding="utf-8")
        lang = "english" if all(re.fullmatch(r"[A-Za-z0-9 ,.'?!-]+", m["text"]) and
                                not re.search(r"\b(hai|nahi|nhi|kya|acha|yaar|kal)\b", m["text"].lower())
                                for m in msgs) else "code_mixed"
        meta.append({"id": sid, "file": fname, "app": "whatsapp", "theme": theme, "language": lang,
                     "owner": "rendered_real_text", "split": "test",
                     "difficulty": ",".join(k for k, v in hard.items() if v) or "clean"})
    with open(META, "w", newline="", encoding="utf-8") as f:
        fields = ["id", "file", "app", "theme", "language", "owner", "split", "difficulty"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for m in meta:
            w.writerow({k: m.get(k, "") for k in fields})
    print(f"rendered {a.n} test screenshots into {IMAGES} (gold in {GOLD})")


if __name__ == "__main__":
    main()
