"""Flexible pasted conversation and WhatsApp export parser."""
import re
from datetime import date

from .schemas import Conversation, Message


# Date first: 27/11/2026, 22:30 - Fatima: Hello
# Also supports: [27/11/2026, 10:30 PM] Fatima: Hello
_DATE_FIRST_RE = re.compile(
    r"^\u200e?\[?(?P<d>\d{1,2})[/.-](?P<m>\d{1,2})[/.-](?P<y>\d{2,4}),?\s+"
    r"(?P<h>\d{1,2})[:.](?P<mi>\d{2})(?:[:.]\d{2})?\s*"
    r"(?P<ap>[aApP]\.?\s?[mM]\.?)?\]?\s*(?:-\s*)?"
    r"(?P<name>[^:]{1,60}?):\s?(?P<text>.*)$"
)

# Time first: [22:30, 27/11/2026] Fatima: Hello
_TIME_FIRST_RE = re.compile(
    r"^\u200e?\[?(?P<h>\d{1,2})[:.](?P<mi>\d{2})(?:[:.]\d{2})?,?\s+"
    r"(?P<d>\d{1,2})[/.-](?P<m>\d{1,2})[/.-](?P<y>\d{2,4})"
    r"\]?\s*(?:-\s*)?"
    r"(?P<name>[^:]{1,60}?):\s?(?P<text>.*)$"
)

_PLAIN_RE = re.compile(
    r"^(?P<name>[^:\[\]]{1,60}?)\s*:\s*(?P<text>.+)$"
)

_MEDIA_RE = re.compile(
    r"<media omitted>|(image|video|audio|sticker|gif|document) omitted",
    re.I
)

_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\u2600-\u27BF]"
)

ME_WORDS = {"me", "you", "i", "main", "mein"}
THEM_WORDS = {"them", "they", "other", "contact"}


def _match_export(line: str):
    """Recognise supported date-first and time-first export formats."""
    match = _DATE_FIRST_RE.match(line) or _TIME_FIRST_RE.match(line)
    return match.groupdict() if match else None


def _looks_like_timestamp(line: str) -> bool:
    """Identify timestamp-looking lines, including unsupported system entries."""
    return bool(re.match(
        r"^\u200e?\[?(?:\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4}|\d{1,2}[:.]\d{2})",
        line
    ))


def _media_kind(text):
    match = _MEDIA_RE.search(text)
    if not match:
        return None
    word = (match.group(1) or "image").lower()
    return {
        "audio": "voice",
        "gif": "image",
        "document": "file"
    }.get(word, word)


def parse_lines(text: str, date_order: str = "auto") -> list[dict]:
    """Return parsed rows containing name, text, time and date."""
    rows = []
    raw = [line.rstrip("\r") for line in text.splitlines()]

    matched = {
        i: match
        for i, line in enumerate(raw)
        if line.strip() and (match := _match_export(line)) is not None
    }

    export_hits = len(matched)
    nonempty = sum(1 for line in raw if line.strip())
    use_export = export_hits >= max(1, nonempty // 3)

    # Infer date order where the dates make it possible.
    if use_export and date_order == "auto":
        firsts = [int(m["d"]) for m in matched.values()]
        seconds = [int(m["m"]) for m in matched.values()]

        if any(value > 12 for value in firsts):
            date_order = "dmy"
        elif any(value > 12 for value in seconds):
            date_order = "mdy"
        else:
            date_order = "dmy"

    for index, line in enumerate(raw):
        if not line.strip():
            continue

        match = matched.get(index) if use_export else None

        if match:
            d = int(match["d"])
            mo = int(match["m"])

            if date_order == "mdy":
                d, mo = mo, d

            y = int(match["y"])
            if y < 100:
                y += 2000

            h = int(match["h"])
            mi = int(match["mi"])

            ap = (match.get("ap") or "").lower().replace(".", "").replace(" ", "")

            if ap == "pm" and h < 12:
                h += 12
            elif ap == "am" and h == 12:
                h = 0

            try:
                iso = date(y, mo, d).isoformat()
            except ValueError:
                iso = None

            rows.append({
                "name": match["name"].strip(),
                "text": match["text"].strip(),
                "time": f"{h:02d}:{mi:02d}",
                "date": iso
            })
            continue

        if use_export:
            # Join genuine continuation lines, but don't attach a new
            # timestamped/system line to the previous message.
            if rows and not _looks_like_timestamp(line):
                rows[-1]["text"] += "\n" + line.strip()
            continue

        match = _PLAIN_RE.match(line.strip())

        if match:
            rows.append({
                "name": match["name"].strip(),
                "text": match["text"].strip(),
                "time": None,
                "date": None
            })
        elif rows:
            rows[-1]["text"] += "\n" + line.strip()

    return rows


def speakers(text: str) -> list[str]:
    """Return distinct speaker names in order of appearance."""
    seen = []
    for row in parse_lines(text):
        if row["name"] not in seen:
            seen.append(row["name"])
    return seen


def to_conversation(
    text: str,
    me_name: str | None = None,
    date_order: str = "auto",
    source: str = "text"
) -> Conversation:
    rows = parse_lines(text, date_order)

    if not rows:
        raise ValueError(
            "No messages found. Use one message per line as 'Name: message'."
        )

    names = []
    for row in rows:
        if row["name"] not in names:
            names.append(row["name"])

    lower = {name.lower(): name for name in names}

    if me_name:
        me = next(
            (name for name in names if name.lower() == me_name.strip().lower()),
            None
        )
        if me is None:
            raise ValueError(
                f"'{me_name}' is not one of the speakers: {', '.join(names)}"
            )
    elif any(word in lower for word in ME_WORDS):
        me = lower[next(word for word in ME_WORDS if word in lower)]
    else:
        raise ValueError(
            "Choose which speaker is you: " + ", ".join(names)
        )

    messages = []
    previous_date = None

    for row in rows:
        media = _media_kind(row["text"])
        message_text = "" if media else row["text"]

        day_label = (
            row["date"]
            if row["date"] and row["date"] != previous_date
            and previous_date is not None
            else None
        )

        previous_date = row["date"] or previous_date

        messages.append(
            Message(
                sender="me" if row["name"] == me else "them",
                text=message_text,
                time=row["time"],
                date=row["date"],
                day_label=day_label,
                media=media,
                has_emoji=bool(_EMOJI_RE.search(message_text))
            )
        )

    others = [name for name in names if name != me]

    return Conversation(
        app="whatsapp" if source == "export" else None,
        contact_name=others[0] if len(others) == 1 else None,
        messages=messages,
        source=source,
        quality={
            "speakers": names,
            "group_chat": len(others) > 1
        }
    )


