"""Central configuration, read from environment variables (.env in development)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    load_dotenv()
except ImportError:  # dotenv is optional
    pass

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
# Model names are configurable so you can switch if Google renames or retires a model.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))

# US$ per 1M tokens, used to log cost per request. Check current prices before the demo.
PRICE_INPUT_PER_M = float(os.getenv("PRICE_INPUT_PER_M", "0.30"))
PRICE_OUTPUT_PER_M = float(os.getenv("PRICE_OUTPUT_PER_M", "2.50"))
PRICE_EMBED_PER_M = float(os.getenv("PRICE_EMBED_PER_M", "0.15"))

DATABASE_URL = os.getenv("DATABASE_URL", "")
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")]

# Default extraction method used by the app: "vlm" (V1), "ocr_llm" (P1) or "baseline" (B0).
DEFAULT_METHOD = os.getenv("DEFAULT_METHOD", "vlm")
TESSERACT_LANG = os.getenv("TESSERACT_LANG", "eng")

# Windows: full path to tesseract.exe if it is not on PATH, e.g. C:\\Program Files\\Tesseract-OCR\\tesseract.exe
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "")

# Conversations (and their replies, commitments, reminders) older than this are deleted automatically.
RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "90"))
# Reply condition used by the product: none, random, rag, profile or rag_profile (see replies.py).
REPLY_MODE = os.getenv("REPLY_MODE", "rag_profile")
