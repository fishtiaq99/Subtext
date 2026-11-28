"""P1: OCR + LLM. Tesseract reads the text with positions; Gemini (text only) structures it.

The LLM never sees the image, which is what makes this a different pipeline from V1.
"""
import json

from .. import llm
from ..ocr import load_image, ocr_lines
from ..schemas import LLMConversation
from .prompts import OCR_LLM_PROMPT
from .validate import to_conversation


def extract_ocr_llm(image_bytes: bytes):
    img = load_image(image_bytes)
    W, H = img.size
    rows = [{"text": l.text, "x0": round(l.x0 / W, 2), "x1": round(l.x1 / W, 2), "y": round(l.y0 / H, 3)}
            for l in ocr_lines(img)]
    prompt = OCR_LLM_PROMPT + "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    data = llm.generate_json("extraction_ocr_llm", [prompt], schema=LLMConversation)
    return to_conversation(data)
