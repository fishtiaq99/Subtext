"""Data shapes shared by the API, the pipeline and the evaluation scripts.

"me" always means the person who took the screenshot (bubbles on the RIGHT);
"them" is the other person (bubbles on the LEFT).
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator
import re

Sender = Literal["me", "them"]
TONES = ["neutral", "friendly", "angry", "sarcastic", "urgent"]
# "uncertain" is used in the product when the model is not confident or the message needs more context.
Tone = Literal["neutral", "friendly", "angry", "sarcastic", "urgent", "uncertain"]

_TIME_RE = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")


class Message(BaseModel):
    sender: Sender
    text: str = ""
    time: Optional[str] = Field(None, description="24-hour HH:MM if visible, else null")
    day_label: Optional[str] = Field(None, description="Day separator above the message, e.g. 'Yesterday'")
    has_emoji: bool = False
    is_quoted_reply: bool = False
    media: Optional[str] = Field(None, description="image, voice, video, sticker, file, or null")
    tone: Optional[Tone] = None
    tone_confidence: Optional[float] = Field(None, description="0-1; low values mean the tone is uncertain")
    date: Optional[str] = Field(None, description="YYYY-MM-DD when known (text/export input)")
    partial: bool = Field(False, description="bubble cut off at the top or bottom of the screenshot")
    flags: list[str] = Field(default_factory=list, description="quality flags, e.g. no_time, time_out_of_order")

    @field_validator("time")
    @classmethod
    def _check_time(cls, v):
        if v in (None, ""):
            return None
        v = v.strip()
        m = _TIME_RE.match(v)
        if not m:
            return None  # drop malformed times instead of failing the whole conversation
        return f"{int(m.group(1)):02d}:{m.group(2)}"


class Conversation(BaseModel):
    app: Optional[str] = Field(None, description="whatsapp, telegram, instagram or other")
    contact_name: Optional[str] = None
    messages: list[Message] = []
    source: Optional[str] = Field(None, description="screenshot, screenshots, text or export")
    quality: dict = Field(default_factory=dict, description="reconstruction report: overlaps, gaps, flags")


# Looser shapes sent to Gemini as response_schema: plain types, no default values
# (some SDK versions reject defaults). Output is validated afterwards by validate.to_conversation.
class _LLMMessage(BaseModel):
    sender: str
    text: str
    time: Optional[str]
    day_label: Optional[str]
    has_emoji: bool
    is_quoted_reply: bool
    media: Optional[str]
    partial: bool


class LLMConversation(BaseModel):
    app: Optional[str]
    contact_name: Optional[str]
    messages: list[_LLMMessage]


class Reply(BaseModel):
    approach: str
    text: str


class ReplySet(BaseModel):
    replies: list[Reply]


class ToneItem(BaseModel):
    index: int
    tone: str
    confidence: float


class CommitmentItem(BaseModel):
    index: int
    kind: str
    owner: str
    action: str
    due_text: Optional[str]
    confidence: float


class CommitmentBatch(BaseModel):
    items: list[CommitmentItem]


class RefinedReply(BaseModel):
    text: str


class ToneBatch(BaseModel):
    labels: list[ToneItem]
