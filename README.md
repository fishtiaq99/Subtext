# Subtext - screenshot-based chat analysis and personalised reply coach (v2)

AI-4009 Generative AI, Assignment 3 (R&D Product track).
Fatima Ishtiaq (23i-0696) and Maham Fatima (23i-0685), Section A.

**Research question (v2):** does retrieving a user's previous messages make reply suggestions closer to how that user
writes, while staying relevant and factually consistent, compared with the current conversation alone (C0) and with
an explicit style profile? Extraction, tone and commitments are supporting product components.

Starting from this zip? Follow section 1. Upgrading an older copy that has your data? Read **UPGRADE.md** first.

```
frontend/app/page.jsx     Next.js app: login, Analyse, History, Commitments, My style, Settings
backend/app/
  main.py                 API routes (token auth on every /api route)
  pipeline.py             the product flow
  textinput.py            pasted chats and WhatsApp exports -> transcript (no AI)
  extraction/             V1 direct VLM, P1 OCR + LLM, B0 Tesseract + rules
  reconstruct.py          merge overlapping screenshots, flag gaps, cut-off messages, odd times (no AI)
  analytics.py            observable statistics with "enough data?" flags (no AI)
  tone.py                 tone read in context, with confidence and an "uncertain" state
  commitments.py          commitment / conditional / suggestion / request / question; due dates by rules
  style.py                style profile from the user's own messages (no AI)
  replies.py              goals, conditions C0-C4, refinement
  db.py                   Supabase Postgres + pgvector, or in-memory; deletion and retention
eval/                     the research-question experiment and every component evaluation
```

## 1. Run it locally

Install Python 3.11/3.12, Node 20+, Git and Tesseract (Windows: UB Mannheim build, then set `TESSERACT_CMD` in `.env`).

```bash
cp .env.example .env            # Windows: copy .env.example .env   -> paste GEMINI_API_KEY and DATABASE_URL
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate      Mac/Linux: source .venv/bin/activate
pip install -r requirements-eval.txt
python -m pytest -q             # 11 tests, no API key needed
uvicorn app.main:app --reload --port 8000
```
Second terminal:
```bash
cd frontend
cp .env.local.example .env.local
npm install
npm run dev                     # http://localhost:3000
```

**Use Supabase now** (history, commitments, reminders and the style corpus must survive restarts; together with the
Gemini API it is your real external integration): supabase.com -> new project -> SQL Editor -> run `backend/sql/schema.sql`
(or `upgrade_v1_to_v2.sql` if you created v1 tables) -> Project Settings -> Database -> Connection string (URI,
transaction pooler) -> `DATABASE_URL` in `.env`. `/health` then shows `"database": "postgres"`.

### Try the product
1. Log in with a username and a PIN (new username = new account).
2. **My style**: import a WhatsApp export of one of your chats (only your own lines are kept). Check the profile.
3. **Analyse**: upload 2-3 consecutive screenshots of a chat (oldest first) or paste a chat. Check the transcript,
   the observations (some say "not enough data" on purpose), the possible readings (hedged, with confidence), and the
   possible commitments. Choose a goal, get 3 replies, refine one ("shorter"), copy it.
4. **Commitments**: confirm an item and set a reminder (3 hours / 24 hours / due date).
5. Wait for the reminder time: a banner appears at the top of Subtext (and a browser notification if you allowed it
   in **Settings**). Delete data in Settings too.

Replies are copy-ready: Subtext never sends messages for the user.

### Deploy
- Backend: Render -> New Web Service -> repo, root `backend`, Docker. Env: `GEMINI_API_KEY`, `DATABASE_URL`,
  `ALLOWED_ORIGINS` (your Vercel URL).
- Frontend: Vercel -> import repo, root `frontend`, env `NEXT_PUBLIC_API_URL=https://<render-name>.onrender.com`.

### Common errors
| Error | Fix |
| --- | --- |
| "Please log in again" | Token expired after a database reset: log in again |
| `GEMINI_API_KEY is not set` | `.env` must be in the repo root; restart uvicorn |
| `503` / overloaded from Gemini | The wrapper now retries 3 times with backoff; for the evaluation use `retry_failed_extraction.py` |
| `TesseractNotFoundError` | Install Tesseract; on Windows set `TESSERACT_CMD` |
| Supabase `prepared statement already exists` | Use the transaction pooler URI (already handled in code) |

## 2. Evaluation (run from the repo root, backend venv active)

Every component needs 50+ labelled test examples kept apart from prompt-writing (dev) examples, metrics, a baseline,
10+ failures grouped by cause, latency and cost. Formats: `data/README.md`.

### 2.1 Research question: replies C0-C4 (most important)
1. Each participant (aim for 6-8, including both of you) exports 1-3 chats **where the other person agreed**
   (WhatsApp -> chat -> More -> Export chat -> Without media). Put them in `data/replies/exports/<owner>/`.
2. List them in `data/replies/owners.csv` (`owner,name_in_export,language`).
3. `python eval/prepare_reply_data.py --per-owner 15` -> time-split style corpora and 80+ test cases.
4. `python eval/run_replies.py --split dev --limit 5 --no-judge` (quick check), then
   `python eval/run_replies.py --split test --seeds 3`.
5. Send each participant their `results/preference_<owner>.csv` (NOT the `_KEY` file). They pick A, B or same.
   Then `python eval/score_preferences.py`.
6. Score 40 rows of `results/judge_check.csv` yourselves (both of you) to show whether the LLM judge can be trusted.

### 2.2 Supporting components
```bash
python eval/retry_failed_extraction.py     # re-runs only failed API calls; accuracy and failure rate reported separately
python eval/prepare_labels.py               # tone + commitment label sheets from your gold transcripts
#   fill label_a (Fatima) / label_b (Maham) separately: 300 tone rows, 200 commitment rows (add commitment-heavy
#   messages from your exports by hand - screenshots alone have few commitments)
python eval/agreement.py tone && python eval/agreement.py commitments
python eval/run_tone.py                     # keyword rules vs zero-shot vs few-shot vs few-shot + context
python eval/run_commitments.py              # keyword rules vs zero-shot vs few-shot
python eval/run_merge.py                    # needs data/merge (20 sets of consecutive screenshots)
python eval/run_refine.py --n 50            # after run_replies
python eval/report.py                       # results/summary.md + charts for the slides
```
Fill the `cause` column of every `*_errors.csv` for 10+ rows. `GET /api/stats` gives live latency and cost.

## 3. Plan to submission (deadline 28 Nov; target 26 Nov)
| Day | Fatima | Maham |
| --- | --- | --- |
| Mon 23 | Send revised proposal; upgrade repo (UPGRADE.md); Supabase | Run the new frontend; collect chat exports from participants |
| Tue 24 | Retry failed extraction; build 20 merge sets; deploy backend | prepare_reply_data; label tone and commitments (column B) |
| Wed 25 | Label tone and commitments (column A); agreement; run_tone, run_commitments, run_merge | run_replies (test); send preference sheets; deploy frontend |
| Thu 26 | Error causes; judge check; report.py; slides | score_preferences; run_refine; demo rehearsal (set a reminder 5 minutes ahead to show it appearing) |
| Fri 27-Sat 28 | Buffer, submission | Buffer, submission |

Submission: revised proposal, instructor approval email, track declaration, GitHub link (instructor access) and
deployed link, results slides, AI-tool declaration (`docs/ai_tool_declaration.md`).

**Both of you must be able to explain every part.** Read `pipeline.py` first: it calls everything else in order.
