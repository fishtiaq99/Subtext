# Subtext: screenshot-based chat analysis and personalised reply coach

AI-4009 Generative AI, final project (Assignment 4), **R&D Product track**.
Fatima Ishtiaq (23i-0696) and Maham Fatima (23i-0685), Section A, FAST-NUCES Islamabad.

Subtext turns a chat (screenshots, pasted text or a WhatsApp export) into a clean transcript, explains what is going
on (observable statistics, hedged tone readings, promises and requests with due dates and reminders) and suggests
three replies **written the way the user writes**, using retrieval over the user's own past messages plus a style
profile. Replies are copy-ready: Subtext never sends messages for the user.

**Research question.** Does retrieving a user's own past messages (RAG), with or without an explicit style profile,
make suggested replies closer to how that user actually writes, compared with the conversation alone?

| | |
|---|---|
| Live app | `https://<your-app>.vercel.app` (frontend) · `https://<your-api>.onrender.com/docs` (API) |
| Status | All core features working end to end; deployed; evaluation complete (see `results/main_table.md`) |
| Paper | `paper/main.pdf` (IEEE conference template, source in `paper/`) |
| Docs | `docs/ARCHITECTURE.md` · `docs/AI_CARD.md` · `docs/REPRODUCIBILITY.md` · `docs/DEPLOYMENT.md` · `docs/ai_tool_declaration.md` |

## Features
1. **Input**: one or more screenshots (names and phone numbers blurred first; images never stored), pasted text or a
   WhatsApp `.txt` export. Overlapping screenshots are merged; gaps and cut-off messages are flagged.
2. **Understand**: reply-time and initiative statistics (with "not enough data" flags), tone per message in context
   with confidence, and commitments/requests/conditionals with due dates resolved by rules.
3. **Reply**: pick a goal (natural, clarify, decline, follow up, confirm, professional); get three replies that take
   different approaches, in the user's style; refine one ("shorter", "more formal").
4. **Follow up**: confirm items, set reminders (in-app banner and browser notification), mark done.
5. **Privacy**: per-user accounts, delete-all-my-data, 90-day retention, prompt-injection warnings.

## Run with Docker (one command)
```bash
cp .env.example .env          # Windows: copy .env.example .env   then paste your GEMINI_API_KEY
docker compose up --build     # Postgres+pgvector, FastAPI backend and Next.js frontend
```
Open http://localhost:3000 (API docs: http://localhost:8000/docs).

## Run without Docker (development)
```bash
cd backend && python -m venv .venv && .venv/Scripts/activate    # Mac/Linux: source .venv/bin/activate
pip install -r requirements-eval.txt
uvicorn app.main:app --reload --port 8000
# second terminal
cd frontend && cp .env.local.example .env.local && npm install && npm run dev
```
Set `DATABASE_URL` in `.env` to a Supabase Postgres URI (run `backend/sql/schema.sql` once) or leave it empty for the
in-memory store. Tesseract is needed for the OCR methods (Windows: set `TESSERACT_CMD`).

## Tests and CI
```bash
cd backend && python -m pytest -q          # 18 tests, no API key needed (Gemini is faked)
python eval/run_retrieval.py --selftest    # offline evaluation smoke test
```
GitHub Actions (`.github/workflows/test.yml`) runs on every push and pull request: backend tests, the offline
evaluation smoke test, a production build of the frontend, `docker compose build`, and (on `main`) triggers the
Render deploy hook. Vercel redeploys the frontend on every push.

## Observability
Every model call (generation and embedding) is logged with component, model, **prompt version**, latency, input and
output tokens, US$ cost and error: stored in the `llm_calls` table, printed as a JSON line to the server log (Render
log stream) and kept in memory. Endpoints: `GET /api/stats` (median and p95 latency, failures and cost per
component) and `GET /api/observability/recent` (latest calls).

## Evaluation and reproducibility
All experiments are in `eval/`; `python eval/reproduce.py` regenerates the paper's tables from the experiment logs
(`--rerun` re-runs everything from the response cache without new API calls). See `docs/REPRODUCIBILITY.md`.

## Repository layout
```
backend/app/   FastAPI app: pipeline.py (product flow), extraction/, reconstruct.py, analytics.py, tone.py,
               commitments.py, style.py, replies.py, safety.py, llm.py (Gemini + logging), db.py
backend/tests/ unit and offline integration tests
frontend/      Next.js app
eval/          experiments, metrics, human-evaluation sheets, reproduce.py
paper/         research paper (LaTeX) and generated tables
docs/          architecture, AI card, reproducibility, deployment, AI tool declaration, pitch
results/       aggregate results (message-level files stay private)
```

Private data (chat exports, labelled messages, rated replies, screenshots) is never committed; see `data/README.md`
for how to obtain or rebuild it.
