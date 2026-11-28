"""Speed up annotation: draft a gold JSON for each screenshot that does not have one yet.

    python eval/preannotate.py               # drafts with the OCR baseline (B0, no API cost)
    python eval/preannotate.py --with vlm    # drafts with Gemini (faster to correct)

IMPORTANT: a draft is NOT gold. Open each file next to its screenshot and fix every message
(sender, text, time) by hand, then delete the "_draft" line. Drafting with one of the methods
you are evaluating can bias the gold data towards that method, so (a) correct carefully and
(b) say in the demo which drafter you used. Using the baseline as the drafter is the safer choice.
"""
import argparse
import json

from common import GOLD, IMAGES, load_meta

from app.extraction.baseline import extract_baseline
from app.extraction.vlm import extract_vlm
from app.preprocess import anonymise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with", dest="drafter", default="baseline", choices=["baseline", "vlm"])
    args = ap.parse_args()
    GOLD.mkdir(parents=True, exist_ok=True)
    for m in load_meta():
        out = GOLD / f"{m['id']}.json"
        if out.exists():
            continue
        img, _ = anonymise((IMAGES / m["file"]).read_bytes())
        conv = extract_baseline(img) if args.drafter == "baseline" else extract_vlm(img)
        data = {"_draft": f"drafted by {args.drafter} - CORRECT BY HAND, then delete this line",
                "messages": [{"sender": x.sender, "text": x.text, "time": x.time, "media": x.media}
                             for x in conv.messages]}
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print("drafted", out.name, len(conv.messages), "messages")


if __name__ == "__main__":
    main()
