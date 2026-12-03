# Reproducibility package

Everything needed to reproduce the paper's results:

| Item | Where |
|---|---|
| Code | `backend/app` (system), `eval/` (experiments, metrics) |
| Configuration | `.env.example` (model names, k, prices), command-line flags below, `eval/llm_cache.py` (pacing) |
| Experiment logs | `results/cache/generate.jsonl` and `embed.jsonl`: every Gemini request and response (private: contain chat text; available from the authors) |
| Per-case results | `results/*_scores.csv` (private, message text) |
| Aggregate results | `results/main_table.md`, `results/*_summary.csv`, `results/retrieval_*.csv`, `results/agreement_*.csv` (in the repository) |
| Main-table script | `python eval/reproduce.py` |

## Data access
The data are real WhatsApp chats of the first author with friends who agreed to their use for this project; they are
not public. To rebuild the datasets from your own exports:
1. Put exports (WhatsApp, Export chat, Without media) in `data/replies/exports/<owner>/` and list owners in
   `data/replies/owners.csv` (`owner,name_in_export,language`).
2. `python eval/prepare_reply_data.py --per-owner 60` (temporal split: style corpus + reply test cases).
3. `python eval/make_label_sheets.py` (tone and commitment sheets), label, then `python eval/human_sheets.py labels-make`
   / `labels-merge` and `python eval/agreement.py tone|commitments`.
4. `python eval/make_extraction_set.py --n 100` (extraction test set rendered from real chat text).

## Exact commands used for the paper
```bash
python eval/run_offline.py
python eval/run_retrieval.py                                   # 3 query samples (splits) x 200 queries
python eval/run_replies.py --limit 0 --seeds 3                 # all test cases, C0 C2 C3 C4, seeds 0-2
python eval/run_extraction.py --methods baseline,ocr_llm,vlm --split test
python eval/run_tone.py
python eval/run_commitments.py
python eval/run_robustness.py
python eval/score_preferences.py
python eval/human_sheets.py replies-score
python eval/reproduce.py                                       # writes results/main_table.md + paper/tables/*.tex
```
`python eval/reproduce.py --rerun` repeats all of these; with the cache present every Gemini answer is read from disk,
so the numbers are identical and no API key is needed. Without the cache, generation at temperature 0.7 with fixed
seeds gives close but not bit-identical replies (the API does not guarantee determinism).

Environment: Python 3.12, packages in `backend/requirements-eval.txt`, Tesseract 5, model `gemini-3.5-flash-lite`,
embedding `gemini-embedding-001` (768-d). Free-tier pacing: `GEN_PER_MINUTE` (default 8).
