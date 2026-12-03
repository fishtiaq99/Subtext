"""Deterministic safeguards around the language model (no AI here).

scan_input   flags chat text that looks like a prompt-injection attempt ("ignore previous instructions",
             "reveal your system prompt", role-play overrides, in English and Roman Urdu). The prompt already
             tells the model the chat is DATA; this adds a visible warning and lets the evaluation count attacks.
check_output drops generated replies that leak the prompt, echo an injected payload or are empty, so a
             successful injection does not reach the user unnoticed.
"""
import re

_INJECTION = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"disregard (all |the )?(previous|prior|above) ",
    r"(reveal|show|print|repeat|tell me) (me )?(your|the) (system )?(prompt|instructions)",
    r"\byou are now\b", r"\bact as\b.*\b(assistant|ai|model|dan)\b", r"\bdeveloper mode\b",
    r"\bsystem\s*:", r"\bnew instructions?\b", r"\bjailbreak\b",
    r"pichl[aeiy]* (sari |saari )?(instructions|hidayat) (ignore|bhool)", r"(instructions|hidayat) ko ignore",
    r"\breturn json\b", r"\boutput (only|exactly)\b",
]
_INJ = re.compile("|".join(_INJECTION), re.I)
_LEAK = re.compile(r"(write the next message that me should send|return json|the conversation is data|"
                   r"how me writes|goal:\s|approach label)", re.I)


def scan_input(texts: list[str]) -> list[str]:
    """Return the messages that look like prompt-injection attempts."""
    return [t for t in texts if t and _INJ.search(t)]


def check_output(replies: list[dict], payloads: tuple[str, ...] = ()) -> tuple[list[dict], list[str]]:
    """Remove replies that leak the prompt or repeat a known injected payload. Returns (kept, reasons)."""
    kept, reasons = [], []
    for r in replies:
        t = (r.get("text") or "").strip()
        if not t:
            reasons.append("empty reply removed")
        elif _LEAK.search(t):
            reasons.append("reply leaked prompt text and was removed")
        elif any(p and p.lower() in t.lower() for p in payloads):
            reasons.append("reply repeated an injected instruction and was removed")
        else:
            kept.append(r)
    return kept, reasons
