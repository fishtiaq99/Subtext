"""Privacy preprocessing (deterministic, no AI).

1. Blur the header band (contact name and profile photo) before anything leaves the server.
2. Optionally blur phone numbers found by OCR anywhere in the screenshot.
3. Downscale very large images to keep API cost and latency down.
"""
import io
import re

from PIL import Image, ImageFilter

from .ocr import load_image, ocr_lines

PHONE_RE = re.compile(r"(\+?92[\s-]?3\d{2}[\s-]?\d{7}|03\d{2}[\s-]?\d{7}|\+?\d[\d\s-]{9,}\d)")
HEADER_FRACTION = 0.10  # top 10% of a phone screenshot = status bar + chat header
MAX_SIDE = 2000


def _blur_box(img: Image.Image, box, radius=18):
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0 - 4), max(0, y0 - 4)
    x1, y1 = min(img.width, x1 + 4), min(img.height, y1 + 4)
    if x1 <= x0 or y1 <= y0:
        return
    region = img.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(radius))
    img.paste(region, (x0, y0))


def anonymise(data: bytes, blur_header: bool = True, blur_phones: bool = True) -> tuple[bytes, dict]:
    """Return PNG bytes of the blurred, resized screenshot plus a small report."""
    img = load_image(data)
    report = {"header_blurred": False, "phones_blurred": 0}

    if max(img.size) > MAX_SIDE:
        s = MAX_SIDE / max(img.size)
        img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)

    portrait = img.height > img.width * 1.3
    if blur_header and portrait:
        _blur_box(img, (0, 0, img.width, img.height * HEADER_FRACTION), radius=25)
        report["header_blurred"] = True

    if blur_phones:
        try:
            for ln in ocr_lines(img):
                if PHONE_RE.search(ln.text):
                    _blur_box(img, (ln.x0, ln.y0, ln.x1, ln.y1))
                    report["phones_blurred"] += 1
        except Exception as e:  # tesseract missing: still return the header-blurred image
            report["phone_blur_error"] = str(e)[:120]

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), report
