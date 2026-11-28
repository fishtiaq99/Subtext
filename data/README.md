# Data formats

Everything the evaluation needs lives here. Real screenshots and style corpora are git-ignored on purpose
(they contain other people's messages); share them privately between the two of you.

## 1. Extraction: `extraction/`

`meta.csv` - one row per screenshot:

| column | values |
| --- | --- |
| id | short unique id, e.g. `wa_017` |
| file | file name inside `images/` |
| app | `whatsapp`, `telegram`, `instagram` |
| theme | `light`, `dark` |
| language | `english`, `roman_urdu`, `code_mixed` |
| owner | whose phone it came from, e.g. `fatima`, `maham`, `vol3` (needed for the reply evaluation) |
| split | `dev` (prompt writing, few-shot examples) or `test` (evaluation only, never look at it while writing prompts) |

`gold/<id>.json` - the correct transcript, typed or corrected by hand:

```json
{"messages": [
  {"sender": "them", "text": "Assignment ka kya scene hai?", "time": "21:05"},
  {"sender": "me",   "text": "Abhi start kiya hai yaar",     "time": "21:12"},
  {"sender": "them", "text": "",  "time": "21:14", "media": "image"}
]}
```

Annotation rules (write these in your guidelines and follow them exactly):
- `me` = right-side bubbles, `them` = left-side bubbles.
- Copy text exactly, including spelling, emojis and Roman Urdu. Do not correct anything.
- `time` in 24-hour `HH:MM`, or `null` if no time is visible.
- Skip the header (it is blurred anyway), system notices and the typing box.
- A message cut off at the top or bottom of the screenshot: include only the visible part.
- For agreement, Maham annotates 10-15 of the same screenshots into `gold_b/` without looking at `gold/`.

`syn_*.png` are synthetic screenshots from `eval/make_synthetic.py`, only for testing the pipeline.
Delete their rows from `meta.csv` (or leave them in `dev`) before reporting results.

## 2. Tone: `tone/labels.csv`

Created by `python eval/prepare_labels.py`. Columns: `row_id, screenshot, split, language, sender, context, text,
label_a, label_b, label`.
- Fatima fills `label_a`, Maham fills `label_b`, separately (hide the other column).
- Labels: `neutral`, `friendly`, `angry`, `sarcastic`, `urgent`.
- Label at least 100 test rows and 10-20 dev rows (2+ per label for few-shot examples).
- `python eval/agreement.py tone` fills `label` where you agree and lists disagreements to settle together.

## 3. Replies: `replies/`

- `contexts.jsonl` - created by `prepare_labels.py`: a chat up to a point where the owner replied, plus their real
  reply (`gold_reply`). Aim for 50+ contexts.
- `users/<owner>.txt` - the owner's own messages, one per line, excluding the gold replies. Add more real messages
  (e.g. from a WhatsApp "Export chat" of your own chats, only your lines) to reach 100+ per owner.

## 4. v2 additions

**Commitments** - `commitments/labels.csv` (made by `prepare_labels.py`), same columns as tone. Labels:
`commitment` (definite promise), `conditional` (promise with a condition: agar/if), `suggestion` (idea, no promise),
`request` (asks the other person to do something), `question`, `none`. Screenshots rarely contain enough promises:
add 100+ rows by hand from your exports (split = test, plus ~20 dev rows), so the test set has 50+ commitments.

**Research question (replies)** - see `eval/prepare_reply_data.py`:
- `replies/owners.csv` - `owner,name_in_export,language`, one row per participant.
- `replies/exports/<owner>/*.txt` - WhatsApp exports without media; only chats where the other person agreed.
  Git-ignored: never commit them.
- Generated: `replies/users/<owner>.txt` (style corpus, older messages) and `replies/contexts.jsonl`
  (later moments where the owner replied; `gold_reply` is what they really wrote; split dev/test).

**Merging** - `merge/pairs.csv` (`id,files,overlapping`; files separated by `;`, oldest first) and
`merge/gold/<id>.json` with the correct combined transcript, each message once. Make ~20 sets from consecutive
screenshots of the same chat; include a few with messages missing between them (`overlapping=no`).
