"""Make screenshot gold transcripts from WhatsApp exports instead of typing them.

1. Export a chat (already done for the reply experiment) and take screenshots of the SAME chat on your phone.
2. Put the screenshots in data/extraction/images/.
3. Fill data/extraction/screens.csv, one row per screenshot:

   id,file,owner,export_file,first_text,last_text,partial_top,partial_bottom,app,theme,language,split
   wa_001,IMG_1234.jpg,fatima,chat_ayesha.txt,have you finished the database,remind me to bring,no,yes,whatsapp,light,english,test

   first_text / last_text: the first words of the first and last messages visible in the screenshot
   (copy enough words to be unique). partial_top / partial_bottom: yes if that message is cut off.
   export_file is a file in data/replies/exports/<owner>/.

    python eval/gold_from_exports.py

For each row it finds that span in the export, writes data/extraction/gold/<id>.json (sender, text, time) and adds
the screenshot to data/extraction/meta.csv. Cut-off messages are marked "visibility": "partial" and left out of
scoring. Open 5 of the gold files next to their screenshots to check them (and fix any by hand).
"""
import csv
import json

from common import EXTRACT_DIR, GOLD, META, REPLY_DIR, read_csv, write_csv

from app.textinput import parse_lines


def norm(s):
    return " ".join((s or "").lower().split())


def main():
    owners = {o["owner"]: o for o in csv.DictReader(open(REPLY_DIR / "owners.csv", encoding="utf-8-sig"))}
    screens = read_csv(EXTRACT_DIR / "screens.csv")
    meta = read_csv(META) if META.exists() else []
    known = {m["id"] for m in meta}
    GOLD.mkdir(parents=True, exist_ok=True)
    ok = 0
    for s in screens:
        me = owners[s["owner"]]["name_in_export"].strip().lower()
        rows = parse_lines((REPLY_DIR / "exports" / s["owner"] / s["export_file"]).read_text(encoding="utf-8", errors="ignore"))
        first, last = norm(s["first_text"]), norm(s["last_text"])
        i = next((k for k, r in enumerate(rows) if first and first in norm(r["text"])), None)
        j = next((k for k in range(i or 0, len(rows)) if last and last in norm(rows[k]["text"])), None) if i is not None else None
        if i is None or j is None:
            print(f"! {s['id']}: could not find {'first' if i is None else 'last'}_text in {s['export_file']} - check spelling")
            continue
        msgs = []
        for k in range(i, j + 1):
            r = rows[k]
            text = r["text"]
            media = None
            if "omitted" in text.lower():
                media, text = "image", ""
            msgs.append({"sender": "me" if r["name"].strip().lower() == me else "them", "text": text,
                         "time": r["time"], "media": media})
        if s.get("partial_top", "").lower().startswith("y"):
            msgs[0]["visibility"] = "partial"
        if s.get("partial_bottom", "").lower().startswith("y"):
            msgs[-1]["visibility"] = "partial"
        (GOLD / f"{s['id']}.json").write_text(json.dumps({"source": "export", "messages": msgs}, ensure_ascii=False,
                                                         indent=2), encoding="utf-8")
        if s["id"] not in known:
            meta.append({k: s[k] for k in ("id", "file", "app", "theme", "language", "split")} | {"owner": s["owner"]})
            known.add(s["id"])
        ok += 1
    write_csv(META, meta, ["id", "file", "app", "theme", "language", "owner", "split"])
    print(f"{ok}/{len(screens)} gold files written; meta.csv now has {len(meta)} screenshots")


if __name__ == "__main__":
    main()
