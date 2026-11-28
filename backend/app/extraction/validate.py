"""Turn raw model JSON into a validated Conversation (deterministic)."""
from ..schemas import Conversation, Message

_SENDER_MAP = {"me": "me", "right": "me", "user": "me", "self": "me", "outgoing": "me",
               "them": "them", "left": "them", "other": "them", "incoming": "them", "contact": "them"}
_MEDIA = {"image", "voice", "video", "sticker", "file"}


def to_conversation(data: dict) -> Conversation:
    if not isinstance(data, dict):
        raise ValueError("model output is not a JSON object")
    msgs = []
    for m in data.get("messages") or []:
        if not isinstance(m, dict):
            continue
        sender = _SENDER_MAP.get(str(m.get("sender", "")).strip().lower())
        if sender is None:
            continue  # cannot use a message without a known side
        media = (m.get("media") or None)
        media = media.lower() if isinstance(media, str) and media.lower() in _MEDIA else None
        msgs.append(Message(sender=sender, text=str(m.get("text") or "").strip(), time=m.get("time"),
                            day_label=m.get("day_label") or None, has_emoji=bool(m.get("has_emoji")),
                            is_quoted_reply=bool(m.get("is_quoted_reply")), media=media,
                            partial=bool(m.get("partial"))))
    return Conversation(app=(data.get("app") or None), contact_name=data.get("contact_name") or None,
                        messages=msgs, source="screenshot")
