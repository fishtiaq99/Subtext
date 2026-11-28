"""Render WhatsApp-style chat screenshots from JSON, with a matching gold file.

Use ONLY for development and testing the pipeline (never in the test split).
    python eval/make_synthetic.py            # writes data/extraction/images/syn_*.png + gold + meta rows
"""
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from common import GOLD, IMAGES, META

CHATS = [
    {"id": "syn_001", "theme": "light", "language": "roman_urdu", "messages": [
        {"sender": "them", "text": "Assignment ka kya scene hai?", "time": "21:05"},
        {"sender": "me", "text": "Abhi start kiya hai yaar", "time": "21:12"},
        {"sender": "them", "text": "Jaldi karo, kal submit karna hai", "time": "21:13"},
        {"sender": "them", "text": "Mujhe slides bhi bhejo", "time": "21:14"},
        {"sender": "me", "text": "Acha theek hai, 11 baje tak bhejti hoon", "time": "21:30"},
        {"sender": "them", "text": "Wah bohat jaldi reply kiya", "time": "22:45"}]},
    {"id": "syn_002", "theme": "dark", "language": "english", "messages": [
        {"sender": "me", "text": "Are we still meeting tomorrow?", "time": "09:10"},
        {"sender": "them", "text": "Yes, at the library", "time": "09:25"},
        {"sender": "me", "text": "Great, see you at 2", "time": "09:26"},
        {"sender": "them", "text": "Can you bring the charger?", "time": "11:40"}]},
    {"id": "syn_003", "theme": "light", "language": "code_mixed", "messages": [
        {"sender": "them", "text": "Bro the quiz was so hard", "time": "13:02"},
        {"sender": "them", "text": "Tumhara kaisa gaya?", "time": "13:02"},
        {"sender": "me", "text": "Bas theek tha, last question nahi aya", "time": "13:20"},
        {"sender": "them", "text": "Same here, sir ne bohat tough diya", "time": "13:21"},
        {"sender": "me", "text": "Let's study together next time", "time": "13:35"}]},
]

THEMES = {"light": dict(bg="#efe7de", me="#d9fdd3", them="#ffffff", text="#111111", meta="#667781", head="#008069"),
          "dark": dict(bg="#0b141a", me="#005c4b", them="#202c33", text="#e9edef", meta="#8696a0", head="#202c33")}


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf",
              "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def to12(t):
    h, m = map(int, t.split(":"))
    return f"{(h % 12) or 12}:{m:02d} {'pm' if h >= 12 else 'am'}"


def render(chat, path):
    W, H = 1080, 2000
    c = THEMES[chat["theme"]]
    img = Image.new("RGB", (W, H), c["bg"])
    d = ImageDraw.Draw(img)
    f, fm, fh = font(40), font(28), font(44)
    d.rectangle((0, 0, W, 200), fill=c["head"])
    d.text((140, 90), "Contact Name", font=fh, fill="#ffffff")
    y = 260
    for m in chat["messages"]:
        tw = d.textlength(m["text"], font=f)
        bw = min(int(tw) + 60 + 150, 900)
        bh = 120
        x0 = W - 40 - bw if m["sender"] == "me" else 40
        d.rounded_rectangle((x0, y, x0 + bw, y + bh), radius=24, fill=c[m["sender"]])
        d.text((x0 + 30, y + 20), m["text"], font=f, fill=c["text"])
        d.text((x0 + bw - 150, y + 78), to12(m["time"]), font=fm, fill=c["meta"])
        y += bh + 30
    d.rectangle((0, H - 140, W, H), fill=c["head"] if chat["theme"] == "dark" else "#f0f2f5")
    img.save(path)


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    GOLD.mkdir(parents=True, exist_ok=True)
    existing = []
    if META.exists():
        with open(META, encoding="utf-8-sig") as f:
            existing = list(csv.DictReader(f))
    ids = {r["id"] for r in existing}
    for chat in CHATS:
        render(chat, IMAGES / f"{chat['id']}.png")
        (GOLD / f"{chat['id']}.json").write_text(json.dumps({"messages": chat["messages"]}, indent=2), encoding="utf-8")
        if chat["id"] not in ids:
            existing.append({"id": chat["id"], "file": f"{chat['id']}.png", "app": "whatsapp", "theme": chat["theme"],
                             "language": chat["language"], "owner": "synthetic", "split": "dev"})
    with open(META, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "file", "app", "theme", "language", "owner", "split"])
        w.writeheader()
        w.writerows(existing)
    print(f"Rendered {len(CHATS)} synthetic screenshots into {IMAGES}")


if __name__ == "__main__":
    main()
