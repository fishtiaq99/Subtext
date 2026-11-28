"""B0 baseline: Tesseract OCR + hand-written layout rules. No AI model is involved.

Sender comes from bubble position, bubbles from vertical gaps, times from a regex.
This is the simple baseline your research question is compared against.
"""
import re

from ..ocr import Line, load_image, ocr_lines
from ..schemas import Conversation, Message

TIME_RE = re.compile(r"(\d{1,2})[:.](\d{2})\s*([ap]\.?\s?m\.?)?", re.I)
TRAILING_TIME_RE = re.compile(r"\s*(\d{1,2}[:.]\d{2}\s*(?:[ap]\.?\s?m\.?)?)\s*[✓✔vV/]*\s*$", re.I)
TIME_ONLY_RE = re.compile(r"^\s*\d{1,2}[:.]\d{2}\s*(?:[ap]\.?\s?m\.?)?\s*[✓✔vV/]*\s*$", re.I)
DAY_RE = re.compile(r"^(today|yesterday|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
                    r"\d{1,2}[ /.-]\w+[ /.-]\d{2,4}|\w+ \d{1,2},? \d{4})$", re.I)
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
SYSTEM_HINTS = ("end-to-end encrypted", "messages and calls are", "type a message", "message...")


def to_24h(s: str):
    m = TIME_RE.search(s or "")
    if not m:
        return None
    h, mi, ap = int(m.group(1)), m.group(2), (m.group(3) or "").lower().replace(".", "").replace(" ", "")
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    if h > 23:
        return None
    return f"{h:02d}:{mi}"


def _side(line: Line, width: int) -> str:
    # Right-aligned bubbles start far from the left edge; left bubbles start near it.
    if line.x0 > 0.30 * width:
        return "me"
    if line.x1 < 0.70 * width:
        return "them"
    return "me" if line.cx > width / 2 else "them"


def extract_baseline(image_bytes: bytes) -> Conversation:
    img = load_image(image_bytes)
    W, H = img.size
    lines = [l for l in ocr_lines(img)
             if H * 0.08 < l.y0 < H * 0.92 and not any(h in l.text.lower() for h in SYSTEM_HINTS)]

    msgs: list[Message] = []
    pending_day = None
    current = None  # dict with lines, side, last_y
    med_h = sorted(l.h for l in lines)[len(lines) // 2] if lines else 20

    def flush():
        nonlocal current
        if not current:
            return
        text = " ".join(current["texts"]).strip()
        time = None
        m = TRAILING_TIME_RE.search(text)
        if m:
            time = to_24h(m.group(1))
            text = text[:m.start()].strip()
        if text or time:
            msgs.append(Message(sender=current["side"], text=text, time=time, day_label=current["day"],
                                has_emoji=bool(EMOJI_RE.search(text))))
        current = None

    for ln in lines:
        centred = abs(ln.cx - W / 2) < 0.08 * W and (ln.x1 - ln.x0) < 0.4 * W
        if centred and DAY_RE.match(ln.text.strip()):
            flush()
            pending_day = ln.text.strip()
            continue
        # A line that is only a timestamp belongs to the bubble just above it, whatever its position.
        if current is not None and TIME_ONLY_RE.match(ln.text) and ln.y0 - current["last_y"] < 1.5 * med_h:
            current["texts"].append(ln.text)
            current["last_y"] = ln.y1
            flush()
            continue
        side = _side(ln, W)
        new_bubble = (current is None or side != current["side"]
                      or ln.y0 - current["last_y"] > 1.1 * med_h
                      or TRAILING_TIME_RE.search(current["texts"][-1] or ""))
        if new_bubble:
            flush()
            current = {"side": side, "texts": [], "last_y": ln.y1, "day": pending_day}
            pending_day = None
        current["texts"].append(ln.text)
        current["last_y"] = ln.y1
    flush()
    return Conversation(app=None, contact_name=None, messages=msgs)
