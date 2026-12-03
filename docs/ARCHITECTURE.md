# Subtext architecture

## System diagram
```mermaid
flowchart LR
  U[User browser<br/>Next.js on Vercel] -- HTTPS JSON, bearer token --> API[FastAPI backend<br/>Docker on Render]
  API --> PRE[preprocess.py<br/>blur names and numbers]
  PRE --> EXT{extraction}
  EXT -->|V1 default| VLM[Gemini VLM]
  EXT -->|P1| OCR[Tesseract OCR] --> LLM1[Gemini text]
  EXT -->|B0| RULES[Tesseract + rules]
  API --> TXT[textinput.py<br/>WhatsApp export parser]
  EXT & TXT --> REC[reconstruct.py<br/>merge, gaps, cut-offs]
  REC --> AN[analytics.py<br/>statistics]
  REC --> TONE[tone.py<br/>Gemini few-shot]
  REC --> COM[commitments.py<br/>Gemini + due-date rules]
  REC --> REP[replies.py<br/>RAG + style profile]
  REP --> EMB[Gemini embedding 768-d]
  EMB --> PG[(Supabase Postgres<br/>+ pgvector)]
  REP --> STY[style.py<br/>style profile]
  REP --> SAF[safety.py<br/>injection scan, output guard]
  API --> PG
  LLMW[llm.py<br/>call log: model, prompt version,<br/>latency, tokens, cost, errors] -.-> PG
```

## Components and responsibilities
| Component | File | Responsibility | AI or deterministic |
|---|---|---|---|
| API and auth | `main.py` | Routes, per-user bearer tokens, error mapping (429/400/502) | Deterministic |
| Product flow | `pipeline.py` | Calls every step in order, stores results, logs calls | Deterministic |
| Anonymisation | `preprocess.py` | Blurs the header (contact name) and phone numbers before any model sees an image | Deterministic (Tesseract boxes) |
| Extraction V1 | `extraction/vlm.py` | Screenshot to structured messages (sender, text, time, media) | **AI**: Gemini vision, JSON schema |
| Extraction P1 | `extraction/ocr_llm.py` | Tesseract text plus layout to messages | OCR deterministic + **AI** structuring |
| Extraction B0 | `extraction/baseline.py` | Tesseract plus bubble-position rules (baseline, offline fallback) | Deterministic |
| Text input | `textinput.py` | Pasted chats and WhatsApp exports to messages | Deterministic (regex parser) |
| Reconstruction | `reconstruct.py` | Merges overlapping screenshots, flags gaps, cut-off messages and odd times | Deterministic |
| Analytics | `analytics.py` | Reply gaps, initiative, unanswered questions, with "not enough data" thresholds | Deterministic |
| Tone | `tone.py` | Tone per message in context (neutral, friendly, angry, sarcastic, urgent) with confidence | **AI**: Gemini few-shot; keyword lexicon is the baseline |
| Commitments | `commitments.py` | Commitment / conditional / suggestion / request / question / none, owner, action, due phrase | **AI** for the kind; **deterministic** due-date resolution and duplicate merging |
| Style profile | `style.py` | Length, Roman Urdu share, casing, punctuation, emoji, formality from the user's messages; style distance | Deterministic |
| Retrieval | `replies.retrieve`, `db.search` | k nearest past messages of the user | **AI** embeddings (gemini-embedding-001, 768-d) + pgvector cosine search |
| Replies | `replies.py` | Three replies with different approaches for a goal; refinement | **AI**: Gemini generation with retrieved examples and profile |
| Safety | `safety.py` | Prompt-injection scan of input; removes replies that leak the prompt or obey an injection | Deterministic |
| Model wrapper | `llm.py` | Gemini calls, JSON parsing, rate limiting, quota errors, call logging | Deterministic |
| Storage | `db.py` | Postgres + pgvector (or in-memory), retention, delete-my-data | Deterministic |
| Frontend | `frontend/app/page.jsx` | Analyse, history, commitments and reminders, my style, settings | Deterministic |

Rule of thumb used in the design: **a language model is only used where judgement on free text is needed**
(reading a screenshot, tone, the kind of a message, writing a reply). Dates, statistics, merging, style features,
deduplication and safety checks are code, so they are exact and testable.

## Data model (Postgres, `backend/sql/schema.sql`)
| Table | Key columns | Notes |
|---|---|---|
| `users` | id, username, pin_hash, token_hash | PIN stored as salted PBKDF2; token as SHA-256 |
| `conversations` | id, user_id, source, method, prompt_version, conversation (JSONB), analytics (JSONB) | Screenshots are never stored |
| `style_messages` | id, user_id, text, embedding `vector(768)` | The user's own past messages; HNSW cosine index |
| `replies` | id, conversation_id, mode, goal, replies (JSONB), retrieved | Every suggestion shown |
| `commitments` | id, user_id, conversation_id, message_index, kind, owner, action, due_text, due_date, due_date_assumed, confidence, status | status: unconfirmed, confirmed, done, dismissed |
| `reminders` | id, user_id, commitment_id, remind_at, note, status, sent_at | pending, sent, cancelled |
| `llm_calls` | request_id, component, model, latency_ms, input_tokens, output_tokens, cost_usd, ok, error | Observability; prompt version is in the JSON log line |

## Deployment
Frontend on Vercel, backend container on Render (`render.yaml`), database on Supabase (Postgres 16 + pgvector),
models on the Gemini API. Secrets live only in the Render, Vercel and GitHub settings. See `DEPLOYMENT.md`.
