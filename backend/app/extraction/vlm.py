"""V1: direct VLM extraction. The screenshot goes straight to Gemini, which returns JSON."""
from .. import llm
from ..schemas import LLMConversation
from .prompts import VLM_PROMPT
from .validate import to_conversation


def extract_vlm(image_bytes: bytes, mime: str = "image/png", few_shot: list | None = None):
    parts = [VLM_PROMPT]
    for ex_img, ex_json in (few_shot or []):  # optional (image bytes, gold JSON string) pairs
        parts += ["Example screenshot:", ("image", ex_img, "image/png"), "Correct JSON:\n" + ex_json]
    parts += ["Now extract this screenshot:", ("image", image_bytes, mime)]
    data = llm.generate_json("extraction_vlm", parts, schema=LLMConversation)
    return to_conversation(data)
