"""Extraction entry point with fallback: if the chosen method fails, try the next one."""
from ..schemas import Conversation

METHODS = ("vlm", "ocr_llm", "baseline")


def extract(image_bytes: bytes, method: str = "vlm", mime: str = "image/png") -> tuple[Conversation, str, list]:
    """Returns (conversation, method_actually_used, errors)."""
    from .baseline import extract_baseline
    from .ocr_llm import extract_ocr_llm
    from .vlm import extract_vlm

    fns = {"vlm": lambda: extract_vlm(image_bytes, mime),
           "ocr_llm": lambda: extract_ocr_llm(image_bytes),
           "baseline": lambda: extract_baseline(image_bytes)}
    order = [method] + [m for m in METHODS if m != method]
    errors = []
    for m in order:
        try:
            return fns[m](), m, errors
        except Exception as e:
            errors.append(f"{m}: {str(e)[:200]}")
    raise RuntimeError("All extraction methods failed: " + " | ".join(errors))
