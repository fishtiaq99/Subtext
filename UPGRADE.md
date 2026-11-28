# Upgrading your v1 repo to v2

`subtext_v2_update.zip` contains ONLY files that are new or changed since v1. It contains no data and no results, so
copying it over your repo will not touch your screenshots, gold files, labels.json, manifest.csv, import script or
results.

## Steps
1. Commit what you have now:
   `git add -A && git commit -m "Before v2 upgrade"`
2. **If you edited any file in the list below yourselves**, keep a copy of your version first, because the zip will
   overwrite it. (Your import script and `eval/run_extraction.py` are NOT in the zip, so your changes there are safe.)
3. Unzip `subtext_v2_update.zip` and copy its contents over your repo folder (merge folders, replace files).
4. `git diff` to review, then `pip install -r backend/requirements-eval.txt` and
   `python -m pytest -q` from `backend/` (11 tests should pass).
5. Supabase: run `backend/sql/upgrade_v1_to_v2.sql` if your tables came from v1, or `schema.sql` for a new project.
6. Commit: `git commit -am "v2: text input, merging, reliability flags, style profile, goals, refinement,
   commitments, reminders, accounts, deletion"` - ideally Fatima commits the backend and Maham the frontend.

## Files in the update
**New:** `backend/app/commitments.py`, `reconstruct.py`, `style.py`, `textinput.py`, `backend/sql/upgrade_v1_to_v2.sql`,
`eval/prepare_reply_data.py`, `retry_failed_extraction.py`, `run_commitments.py`, `run_merge.py`, `run_refine.py`,
`score_preferences.py`, `UPGRADE.md`.

**Changed:** `backend/app/analytics.py`, `config.py`, `db.py`, `extraction/prompts.py`, `extraction/validate.py`,
`llm.py`, `main.py`, `pipeline.py`, `replies.py`, `schemas.py`, `tone.py`,
`backend/requirements.txt`, `backend/sql/schema.sql`, `backend/tests/*`, `eval/agreement.py`, `prepare_labels.py`,
`report.py`, `run_replies.py`, `run_tone.py`, `frontend/app/page.jsx`, `globals.css`, `README.md`, `.env.example`,
`.gitignore`, `data/README.md`, `docs/*`.

**Deleted:** `backend/app/telegram_bot.py`. The Telegram integration was removed: replies are copy-ready and
reminders appear inside the web app. Delete that file from your repo yourself (`git rm backend/app/telegram_bot.py`),
because copying the zip over your repo cannot remove files. Remove `TELEGRAM_BOT_TOKEN` from your `.env`.

## What changed for your existing work
- **Extraction results stay valid.** `run_extraction.py` is unchanged. Run `eval/retry_failed_extraction.py` to
  re-try the 7 failed calls and report accuracy on successful calls separately from the API failure rate. It skips
  gold messages marked hidden or partial (`"visibility": "hidden"/"partial"`, or `"partial": true`). If your gold
  files mark them differently, change `primary_gold()` in `eval/common.py`.
- **Gemini calls** now retry 3 times with exponential backoff (2, 4, 8 s), which is what the 503 errors needed.
- **The API now needs a login.** Every `/api` route except `/api/auth/login` needs `Authorization: Bearer <token>`.
  The website handles this; if you test in Swagger, call `/api/auth/login` first and use "Authorize".
- **`eval/prepare_labels.py`** no longer writes reply contexts (that is `prepare_reply_data.py` now) and also writes
  a commitments sheet. It never overwrites an existing labels file.
- **The README** for your dataset said "synthetic" for real screenshots - fix that sentence in your data README
  before submitting.
