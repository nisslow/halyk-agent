# Halyk AI Challenge Agent

Submission for **Halyk AI Challenge 2026** (team `MENSUS`). It reads borrower PDFs (loan contracts, amendments, KYC files, audits) and a transaction ledger (`master_ledger_2025.csv`), checks financial covenants, and writes `COMPLIANT` or `BREACH` verdicts with the matching transaction ID into `submission.json`.

## Two modes in this repository

| Mode | Entry point | How it works | What you need |
| --- | --- | --- | --- |
| **Hackathon LLM-only** (used for submission) | `run_agent.bat` → `scripts/run_hackathon_agent.py` | Extracts text with PyMuPDF (EasyOCR fallback) and sends context directly to OpenRouter or a local LLM | Python 3.11+ and an OpenRouter key (or local server) |
| **Modular Hybrid RAG pipeline** | `scripts/run_pipeline.py` / `halyk_agent.main` | `bge-m3` embeddings + BM25 + Qdrant + temporal filtering + KuzuDB + Z3 checks | Qdrant, GPU recommended for embeddings, pre-ingested docs |

## How the submission pipeline works

1. **Map documents** (`scripts/map_documents.py`) — scans PDFs with PyMuPDF, extracts `ACC-XXXX` identifiers, and links each file to a borrower scenario.
2. **Parse metadata** — labels each document (`CONTRACT`, `AMENDMENT`, `KYC`, `AUDIT`), reads effective dates, and skips outdated versions.
3. **Extract covenants** — prompts an LLM with Pydantic structured output (`limit_value`, `limit_type`: `MAX` / `MIN` / `RATIO`, `transaction_category`, and `transaction_category_denominator`).
4. **Classify transactions** — keyword filter first, then batched LLM classification.
5. **Compute metrics and verdicts** — sums matched rows with currency conversion, computes ratios, compares actual vs. limit, and records `evidence_txn_id` for breaches.

The runner caches document metadata and covenant definitions as JSON, uses `ThreadPoolExecutor` (up to 12 borrowers in parallel), retries failed API calls with `tenacity`, and resumes from `debug_runs/` if restarted.

## Quick start (submission mode)

Requirements: Python 3.11+, and either an [OpenRouter](https://openrouter.ai) API key or a local OpenAI-compatible server (LM Studio / Ollama).

```bash
git clone https://github.com/nisslow/halyk-agent.git
cd halyk-agent

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

Edit `run_agent.bat` (Windows) or export the same variables in your shell:

```bat
set DATASET_DIR=path\to\agentic-bank-dataset
set LLM_PROVIDER=openrouter
set LLM_MODEL=deepseek/deepseek-v4-flash-0731
set OPENROUTER_API_KEY=sk-or-v1-your-key-here
set MAX_WORKERS=12
```

For a local model instead of OpenRouter:

```bat
set LLM_PROVIDER=local
set LLM_MODEL=your-local-model-name
set LOCAL_BASE_URL=http://localhost:1234/v1
```

Run both steps:

```bash
python scripts/map_documents.py
python scripts/run_hackathon_agent.py
```

The output goes to `submission.json`.

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATASET_DIR` | `./agentic-bank-public` | Path to the dataset folder |
| `LLM_PROVIDER` | `openrouter` | `openrouter` or `local` |
| `LLM_MODEL` | `deepseek/deepseek-v4-flash-0731` | Model ID |
| `OPENROUTER_API_KEY` | — | OpenRouter API key |
| `LOCAL_BASE_URL` | `http://localhost:1234/v1` | Endpoint for a local LLM |
| `MAX_WORKERS` | `12` | Parallel worker threads |
| `SCENARIO_FILTER` | — | Optional filter, e.g. `S1,S2,B3` |

## Evaluation

If `ground_truth.json` is present, the script evaluates automatically. You can also run the harness directly:

```bash
python src/halyk_agent/eval/harness.py ground_truth.json submission.json
```

Scoring per covenant (max 1.0): `0.50` status match (`COMPLIANT` / `BREACH`), `0.30` numeric accuracy within 5%, `0.20` matching `evidence_txn_id`.

## Repository layout

- `scripts/` — `map_documents.py`, `run_hackathon_agent.py`, `run_pipeline.py`, `run_fast.py`, `preprocess_data.py`, `generate_test_data.py`, `ingest_public_dataset.py`
- `src/halyk_agent/` — `ingestion/` (PyMuPDF, EasyOCR, CSV loader, LLM extractor), `retrieval/` (hybrid BM25 + embeddings), `graph/` (KuzuDB + RapidFuzz entity resolution), `validation/` (Z3 solver), `proof/`, `eval/`, `utils/`, `main.py`
- `tests/` — unit and integration tests (plus root `test_*.py` checks)
- `Dockerfile`, `config/settings.yaml`, `.env.example`, `pyproject.toml`, `requirements.txt`

## License

MIT
