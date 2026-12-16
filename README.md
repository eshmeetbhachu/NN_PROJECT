---
title: P18 Hybrid Search Research Assistant
emoji: 🔎
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# 🔎 Hybrid Search Research Assistant (P18)

Upload research-paper PDFs, ask a question, and get an answer that **cites the exact paper and page** it came from.
The core AI work is the **search**: keyword search (BM25), meaning search (dense vectors) and a neural reranker,
combined and evaluated against single methods on standard benchmarks.

- **Live app:** `<paste the Hugging Face Space URL here>`
- **Team:** Eshmeet Singh Bhachu (`<roll no>`), `<partner name>` (`<roll no>`)
- **Course:** Neural Networks and Deep Learning Lab: Mini AI Product Development Project

## Problem

Researchers often need one fact from many long papers. Keyword search misses paraphrases ("heart attack" vs
"myocardial infarction"), and meaning-based search misses exact terms (gene names, numbers). A plain chatbot can
invent answers. **Users:** students and researchers who read many papers. **Goal:** find the right passage reliably
and answer only from it, with citations.

## Features

- Upload 1 to 5 PDFs; text is split into page-numbered passages
- 4 retrieval methods you can switch between: BM25, Dense, Hybrid (RRF), Hybrid + Reranker
- Answers written only from the retrieved passages, with `[1]`, `[2]` citations to file + page
- Says *"I could not find this in the uploaded papers."* when the answer isn't there
- "Compare all 4 methods" view on your own question
- Input validation and clear error messages (wrong file type, too large, no text, empty question)

## Architecture

![Architecture](docs/architecture.png)

1. **Ingest** (`backend/ingest.py`): PyMuPDF extracts each page; pages are cut into 200-word chunks with a 40-word overlap, each keeping its file name and page number.
2. **Index** (`backend/retrieval.py`): a BM25 keyword index and a FAISS vector index of `bge-small` embeddings.
3. **Retrieve**: BM25 and dense search each return 50 candidates. **Reciprocal Rank Fusion** merges them, and a **cross-encoder** re-reads the top 50 together with the question.
4. **Answer** (`backend/llm.py`): the top-k passages go to an LLM (Groq), which must cite them or say "not found".
5. **API** (`backend/main.py`, FastAPI): `GET /health`, `POST /upload`, `POST /ask`.
6. **UI** (`frontend/app.py`, Streamlit): talks only to the API.

## Tech stack

| Area | Tools |
|---|---|
| Retrieval | bm25s (BM25), sentence-transformers (`BAAI/bge-small-en-v1.5`), FAISS, cross-encoder reranker |
| LLM | Groq API (`llama-3.3-70b-versatile`) |
| Backend | FastAPI + Uvicorn |
| Frontend | Streamlit |
| Experiments | Google Colab (T4 GPU), ir-measures, scikit-learn, pandas, matplotlib |
| Deployment | Docker on Hugging Face Spaces |

## Repository structure

```
backend/      main.py (API) · ingest.py · retrieval.py · llm.py
frontend/     app.py (Streamlit UI)
experiments/  p18_core.py · notebook1_retrieval.ipynb · notebook2_reranking_and_ours.ipynb
results/      final_results.csv and graphs from the notebooks
eval/         test_questions.json · eval_answers.py · eval_summary.csv
docs/         architecture.png
Dockerfile · start.sh · requirements.txt · .env.example
```

## Run locally

Python 3.11 recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Mac/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env        # then put your Groq API key in .env (Windows: copy .env.example .env)
```

Terminal 1 (backend):
```bash
uvicorn backend.main:app --port 8000      # API test page: http://localhost:8000/docs
```
Terminal 2 (frontend):
```bash
streamlit run frontend/app.py             # opens http://localhost:8501
```

Or run both with Docker:
```bash
docker build -t p18 .
docker run -p 7860:7860 --env-file .env p18   # open http://localhost:7860
```

## Deployment (Hugging Face Spaces)

1. Create a new Space → SDK: **Docker** (the YAML block at the top of this README configures it).
2. Push this repository to the Space.
3. Space **Settings → Variables and secrets**: add secret `GROQ_API_KEY`, and variable `RRF_K` (value from Notebook 1).
4. Wait for the build. The app is served on port 7860.

API keys are never stored in the code: they are read from environment variables (`.env` locally, Space secrets online).

## Models and datasets

| Item | Used for | Source | Licence |
|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | dense retrieval | [Hugging Face](https://huggingface.co/BAAI/bge-small-en-v1.5) | MIT |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | reranking (app) | [Hugging Face](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) | Apache-2.0 |
| `BAAI/bge-reranker-base` | reranking (experiments) | [Hugging Face](https://huggingface.co/BAAI/bge-reranker-base) | MIT |
| `sentence-transformers/all-MiniLM-L6-v2`, `BAAI/bge-base-en-v1.5` | embedding-size comparison | Hugging Face | Apache-2.0 / MIT |
| Llama 3.3 70B via Groq | answer generation | [Groq](https://console.groq.com) | Llama 3.3 Community Licence, Groq terms |
| SciFact (BEIR) | main benchmark | [BEIR](https://github.com/beir-cellar/beir), [SciFact](https://github.com/allenai/scifact) | see source pages (research use) |
| NFCorpus (BEIR) | domain-shift test | [BEIR](https://github.com/beir-cellar/beir) | see source page (research use) |
| 3 arXiv papers (Transformer, BERT, RAG) | answer evaluation | arXiv 1706.03762, 1810.04805, 2005.11401 | arXiv licence; downloaded at runtime, not stored in the repo |

**Preprocessing:** benchmark documents = title + abstract; PDFs → page text → 200-word chunks with 40-word overlap.
**Privacy:** uploaded PDFs are kept only in server memory for the session and are not saved to disk. Do not upload confidential documents to the public demo.

## Evaluation

### 1. Retrieval experiments (SciFact test set, tuned on the train set only)

Metrics: **nDCG@10** (are the right documents near the top?), **Recall@100**, **MRR@10**, and latency per query.
Full table: `results/final_results.csv`.

| Method | nDCG@10 | R@100 | ms/query |
|---|---|---|---|
| BM25 | `<fill>` | `<fill>` | `<fill>` |
| Dense (bge-small) | `<fill>` | `<fill>` | `<fill>` |
| Hybrid RRF (k = `<fill>`) | `<fill>` | `<fill>` | `<fill>` |
| Hybrid + best reranker | `<fill>` | `<fill>` | `<fill>` |
| **Adaptive hybrid (ours)** | `<fill>` | `<fill>` | `<fill>` |

**Our method: query-adaptive fusion.** Instead of one fixed BM25/dense weight, a small gradient-boosting model
predicts the best weight per query from cheap signals (query length, score gaps, top-10 agreement). Compared with
a fixed weight: `<fill: nDCG change, p-value>`. **Domain shift (NFCorpus):** `<fill: one sentence>`.

### 2. End-to-end answer evaluation (`eval/`)

15 questions on 3 papers: 7 with answers present, 4 absent, 4 ambiguous. Each is asked with all 4 methods.
Full results: `eval/eval_results.csv`.

| Method | Retrieval hit@5 | Answer accuracy | Citation rate | "Not found" on absent |
|---|---|---|---|---|
| BM25 | `<fill>` | `<fill>` | `<fill>` | `<fill>` |
| Dense | `<fill>` | `<fill>` | `<fill>` | `<fill>` |
| Hybrid | `<fill>` | `<fill>` | `<fill>` | `<fill>` |
| Hybrid + Reranker | `<fill>` | `<fill>` | `<fill>` | `<fill>` |

Ambiguous questions were scored by hand (1–3 rubric in `eval/test_questions.json`): `<fill>`.

## Limitations

- Sessions live in memory: indexes are lost when the server restarts, and there is no user login or access control.
- Scanned PDFs (images) have no text layer and need OCR, which is not included.
- On the free CPU host, indexing large PDFs and reranking take a few seconds.
- The LLM can still misread a passage; the citations let the user check every claim.
- Documents are fixed after upload; to update a paper, upload again.
- The evaluation sets are small (300 benchmark queries, 15 end-to-end questions); results may differ on other domains.

## Team contributions

| Member | Contribution |
|---|---|
| Eshmeet Singh Bhachu | Retrieval experiments (Notebook 1), backend: ingestion, retrieval, LLM answering, FastAPI; answer evaluation |
| `<partner name>` | Reranking + adaptive fusion + domain-shift experiments (Notebook 2), Streamlit frontend, Docker + deployment, README, report |

## AI assistance disclosure

We used an AI coding assistant (Claude, by Anthropic) to help write and debug code, plan the project and draft
documentation. All code was run, tested and reviewed by us, and we can explain every part of it. All reported
results come from our own runs.

## Acknowledgements

BEIR benchmark, SciFact and NFCorpus authors; Hugging Face model authors (BAAI, sentence-transformers); bm25s, FAISS, FastAPI and Streamlit.
