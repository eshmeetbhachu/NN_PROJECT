# 🔎 Hybrid Search Research Assistant (P18)

Upload research-paper PDFs, ask a question, and get an answer that **cites the exact paper and page** it came from.
The core AI work is the **search**: keyword search (BM25), meaning search (dense vectors), their fusion and neural
reranking, compared against each other on standard benchmarks.

- **Live app:** `<paste the Streamlit app URL here>`
- **Backend API:** `<paste the Render URL here>` (interactive API docs at `/docs`)
- **Team:** Eshmeet Singh Bhachu (`<roll no>`), Angad Devgan (`<roll no>`)
- **Course:** Neural Networks and Deep Learning Lab: Mini AI Product Development Project

> The app runs on free hosting. If it has not been used for a while, the backend sleeps; the first request then
> takes about a minute while it wakes up.

## Problem

Researchers often need one fact from many long papers. Keyword search misses paraphrases ("heart attack" vs
"myocardial infarction"), and meaning-based search misses exact terms (gene names, numbers). A plain chatbot can
invent answers. **Users:** students and researchers who read many papers. **Goal:** find the right passage reliably
and answer only from it, with citations.

## Features

- Upload 1 to 5 PDFs; text is split into page-numbered passages
- Retrieval methods you can switch between: **Hybrid (default)**, Dense, BM25, and Hybrid + Reranker (local runs)
- Answers written only from the retrieved passages, with `[1]`, `[2]` citations to file + page
- Says *"I could not find this in the uploaded papers."* when the answer isn't there
- "Compare all methods" view on your own question
- Input validation and clear error messages (wrong file type, too large, no text, empty question)

## Architecture

![Architecture](docs/architecture.png)

1. **Ingest** (`backend/ingest.py`): PyMuPDF extracts each page; pages are cut into 200-word chunks with a 40-word overlap, each keeping its file name and page number.
2. **Index** (`backend/retrieval.py`): a BM25 keyword index and a FAISS vector index of `bge-small` embeddings (run through FastEmbed/ONNX, which needs far less memory than PyTorch).
3. **Retrieve**: BM25 and dense search each return 50 candidates; **Reciprocal Rank Fusion** (k = 5, tuned in Notebook 1) merges them. Optionally a **cross-encoder** re-reads the top 50.
4. **Answer** (`backend/llm.py`): the top-k passages go to an LLM (Groq, `openai/gpt-oss-120b`), which must cite them or say "not found".
5. **API** (`backend/main.py`, FastAPI): `GET /health`, `POST /upload`, `POST /ask`.
6. **UI** (`frontend/app.py`, Streamlit): talks only to the API.

**Deployment:** the backend runs on **Render** (free web service); the frontend runs on **Streamlit Community Cloud**
and reaches the backend through the `API_URL` secret.

## Tech stack

| Area | Tools |
|---|---|
| Retrieval | bm25s (BM25), FastEmbed (`BAAI/bge-small-en-v1.5`, ONNX), FAISS, cross-encoder reranker |
| LLM | Groq API (`openai/gpt-oss-120b`) |
| Backend | FastAPI + Uvicorn, hosted on Render |
| Frontend | Streamlit, hosted on Streamlit Community Cloud |
| Experiments | Google Colab (T4 GPU), sentence-transformers, ir-measures, scikit-learn, pandas, matplotlib |

## Repository structure

```
backend/      main.py (API) · ingest.py · retrieval.py · llm.py
frontend/     app.py (Streamlit UI) · requirements.txt (frontend-only dependencies)
experiments/  p18_core.py · notebook1_retrieval.ipynb · notebook2_reranking_and_ours.ipynb
results/      results and graphs from the notebooks
eval/         test_questions.json · eval_answers.py · eval_results.csv · eval_summary.csv
docs/         architecture.png
render.yaml   Render deployment settings (backend)
requirements.txt · .env.example
```

## Run locally

Python 3.11 recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt -r frontend/requirements.txt
copy .env.example .env     # Mac/Linux: cp .env.example .env   then put your Groq API key in .env
```

Terminal 1 (backend):
```bash
uvicorn backend.main:app --port 8000      # API test page: http://localhost:8000/docs
```
Terminal 2 (frontend):
```bash
streamlit run frontend/app.py             # opens http://localhost:8501
```
The first backend start downloads the models (about 100–200 MB) into `models_cache/`.

## Deployment

**Backend on Render (free):**
1. render.com → sign in with GitHub → **New → Blueprint** → pick this repo. Render reads `render.yaml`.
2. When asked, paste the Groq key as `GROQ_API_KEY`. Other settings come from `render.yaml`
   (`RRF_K=5`, `GROQ_MODEL`, and `ENABLE_RERANKER=0` because the free server has 512 MB of memory).
3. After the build, open `https://<your-service>.onrender.com/health`; it should show `{"status":"ok",...}`.

**Frontend on Streamlit Community Cloud (free):**
1. share.streamlit.io → sign in with GitHub → **Create app** → this repo, branch `main`, main file `frontend/app.py`.
2. **Advanced settings → Secrets:** `API_URL = "https://<your-service>.onrender.com"` (no slash at the end).
3. Deploy. The app installs only `frontend/requirements.txt`; it holds no AI models.

API keys are never stored in the code: they are read from environment variables (`.env` locally, the Render
dashboard and Streamlit secrets online).

## Models and datasets

| Item | Used for | Source | Licence |
|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | dense retrieval (app + experiments) | [Hugging Face](https://huggingface.co/BAAI/bge-small-en-v1.5) | MIT |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` (ONNX copy `Xenova/ms-marco-MiniLM-L-6-v2` in the app) | reranking | [Hugging Face](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) | Apache-2.0 |
| `BAAI/bge-reranker-base` | reranking (experiments) | [Hugging Face](https://huggingface.co/BAAI/bge-reranker-base) | MIT |
| `sentence-transformers/all-MiniLM-L6-v2`, `BAAI/bge-base-en-v1.5` | embedding-size comparison | Hugging Face | Apache-2.0 / MIT |
| `openai/gpt-oss-120b` via Groq | answer generation | [Groq](https://console.groq.com) | Apache-2.0; Groq terms of use |
| SciFact (BEIR) | main benchmark | [BEIR](https://github.com/beir-cellar/beir), [SciFact](https://github.com/allenai/scifact) | see source pages (research use) |
| NFCorpus (BEIR) | domain-shift test | [BEIR](https://github.com/beir-cellar/beir) | see source page (research use) |
| 3 arXiv papers (Transformer, BERT, RAG) | answer evaluation | arXiv 1706.03762, 1810.04805, 2005.11401 | arXiv licence; downloaded at runtime, not stored in the repo |

**Preprocessing:** benchmark documents = title + abstract; PDFs → page text → 200-word chunks with 40-word overlap.
**Privacy:** uploaded PDFs are kept only in server memory for the session and are not saved to disk. Do not upload confidential documents to the public demo.

## Evaluation

### 1. Retrieval experiments (SciFact test set, 300 queries; settings tuned on the train set only)

Metrics: **nDCG@10** (are the right documents near the top?), **Recall@100**, and latency per query (Colab T4 GPU).
Full tables: `results/results_notebook1.csv`, `results/final_results.csv`.

| Method | nDCG@10 | R@100 | ms/query |
|---|---|---|---|
| BM25 | 0.686 | 0.913 | 13.8 |
| Dense (bge-small) | 0.713 | 0.942 | 13.6 |
| Hybrid RRF (k = 5) | 0.726 | 0.965 | 27.5 |
| Hybrid weighted (α = 0.6) | **0.735** | 0.967 | 27.6 |
| Hybrid + bge-reranker-base (top 20), best reranker setting | 0.726 | 0.967 | 606.0 |
| Hybrid + MiniLM reranker (top 20) | 0.701 | 0.967 | 161.3 |
| Adaptive hybrid (ours) | 0.733 | 0.967 | 22.3 |
| Dense (bge-base, larger model) | 0.740 | 0.967 | 18.3 |

**Findings**
- **Hybrid beats both single methods**: BM25 and dense fail on different queries, so combining them helps.
- **Off-the-shelf rerankers did not help** on scientific claims and were 6–27× slower; both were trained mainly on
  web-search data. The app therefore defaults to plain Hybrid.
- **Our method, query-adaptive fusion**, predicts a BM25/dense weight per query from cheap signals (query length,
  score gaps, top-10 agreement). On SciFact it matched but did not beat the fixed weight (0.733 vs 0.735;
  14 queries improved, 16 hurt; paired t-test p = 0.57). The oracle, which picks the best weight for every query,
  reaches **0.792**, so per-query weighting has real headroom that our simple predictor does not capture yet.
- **Domain shift (NFCorpus, no retuning):** adaptive hybrid scored highest (nDCG@10 0.371 vs 0.365 for hybrid,
  0.343 dense, 0.321 BM25, 0.345 hybrid + reranker); this small gain was not tested for significance.

### 2. End-to-end answer evaluation (`eval/`)

15 questions on 3 papers: 7 with answers present, 4 absent, 4 ambiguous. Each is asked with all 4 methods.
Full results: `eval/eval_results.csv`, summary: `eval/eval_summary.csv`.

| Method | Retrieval hit@5 | Answer accuracy | Citation rate | "Not found" on absent | Ambiguous (manual, 1–3) |
|---|---|---|---|---|---|
| BM25 | 0.71 | 0.71 | 0.71 | 1.00 | 1.75 |
| Dense | 0.86 | 0.86 | 0.71 | 1.00 | 2.25 |
| Hybrid | 0.71 | 0.86 | 0.86 | 1.00 | 1.75 |
| Hybrid + Reranker | 0.71 | 0.86 | 0.71 | 1.00 | 2.25 |

All methods correctly answered "not found" for every absent question. Ambiguous questions were scored by hand with
the rubric in `eval/test_questions.json`. With only 7 answerable questions, differences of one question
(0.14) between methods are within noise.

## Limitations

- **Free hosting:** the Render backend sleeps after 15 minutes without use (about 1 minute to wake), has 512 MB of
  memory and a small share of one CPU, so indexing long PDFs is slow. The reranker is switched off online for memory.
- The app uses **RRF** fusion. Weighted fusion scored slightly higher on SciFact (nDCG@10 0.735 vs 0.726), but RRF uses
  only ranks, so it does not depend on score scales tuned to one dataset.
- Sessions live in memory: uploads are lost when the server restarts or sleeps, and there is no user login.
- Scanned PDFs (images) have no text layer and need OCR, which is not included.
- The LLM can still misread a passage; the citations let the user check every claim.
- The evaluation sets are small (300 benchmark queries, 15 end-to-end questions); results may differ on other domains.

## Team contributions

| Member | Contribution |
|---|---|
| Eshmeet Singh Bhachu | Retrieval experiments (Notebook 1), backend: ingestion, retrieval, LLM answering, FastAPI; answer evaluation; Render deployment |
| Angad Devgan | Reranking + adaptive fusion + domain-shift experiments (Notebook 2), Streamlit frontend and Streamlit Cloud deployment, README, report |

## AI assistance disclosure

We used an AI coding assistant (Claude, by Anthropic) to help write and debug code, plan the project and draft
documentation. All code was run, tested and reviewed by us, and we can explain every part of it. All reported
results come from our own runs.

## Acknowledgements

BEIR benchmark, SciFact and NFCorpus authors; Hugging Face model authors (BAAI, sentence-transformers); bm25s,
FastEmbed, FAISS, FastAPI and Streamlit.
