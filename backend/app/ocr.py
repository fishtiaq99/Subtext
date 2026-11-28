"""Tesseract OCR helpers: words -> lines with coordinates.

Used by the B0 baseline, the P1 (OCR + LLM) pipeline and the auto-blur step.
"""
import io
from dataclasses import dataclass

from PIL import Image, ImageOps

from . import config


@dataclass
class Line:
    text: str
    x0: int
    y0: int
    x1: int
    y1: int
    conf: float

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2

    @property
    def h(self):
        return self.y1 - self.y0


def load_image(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def is_dark(img: Image.Image) -> bool:
    from PIL import ImageStat

    return ImageStat.Stat(img.convert("L").resize((64, 128))).mean[0] < 110


def prepare_for_ocr(img: Image.Image) -> tuple[Image.Image, float]:
    """Greyscale, invert dark mode, upscale small screenshots. Returns image and scale factor."""
    g = img.convert("L")
    if is_dark(img):
        g = ImageOps.invert(g)
    scale = 1.0
    if g.width < 1000:
        scale = 2.0
        g = g.resize((int(g.width * scale), int(g.height * scale)), Image.LANCZOS)
    g = ImageOps.autocontrast(g)
    return g, scale


def ocr_lines(img: Image.Image, min_conf: float = 30) -> list[Line]:
    """Run Tesseract and return text lines in ORIGINAL image coordinates, top to bottom."""
    import pytesseract

    if config.TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
    prepared, scale = prepare_for_ocr(img)
    d = pytesseract.image_to_data(prepared, lang=config.TESSERACT_LANG, config="--psm 11",
                                  output_type=pytesseract.Output.DICT)
    # psm 11 = sparse text: finds bubbles anywhere. Group words into lines by vertical overlap.
    words = []
    for i, txt in enumerate(d["text"]):
        txt = (txt or "").strip()
        conf = float(d["conf"][i]) if str(d["conf"][i]) not in ("-1", "") else -1
        if not txt or conf < min_conf:
            continue
        x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        words.append((x / scale, y / scale, (x + w) / scale, (y + h) / scale, txt, conf))
    words.sort(key=lambda w: (w[0], w[1]))  # left to right, so gaps are measured from the nearest word

    lines: list[list] = []
    for w in words:
        placed = False
        for ln in lines:
            ly0 = min(x[1] for x in ln)
            ly1 = max(x[3] for x in ln)
            overlap = min(ly1, w[3]) - max(ly0, w[1])
            gap_x = w[0] - max(x[2] for x in ln)
            if overlap > 0.5 * min(ly1 - ly0, w[3] - w[1]) and gap_x < 0.12 * img.width:
                ln.append(w)
                placed = True
                break
        if not placed:
            lines.append([w])

    out = []
    for ln in lines:
        ln.sort(key=lambda w: w[0])
        out.append(Line(" ".join(w[4] for w in ln), int(min(w[0] for w in ln)), int(min(w[1] for w in ln)),
                        int(max(w[2] for w in ln)), int(max(w[3] for w in ln)),
                        sum(w[5] for w in ln) / len(ln)))
    out.sort(key=lambda l: (l.y0, l.x0))
    return out
