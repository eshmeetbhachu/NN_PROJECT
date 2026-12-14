"""
p18_core.py - shared toolbox for the P18 Hybrid Search notebooks.

Both notebooks import this file, so the search code is written once.
Put it in:  MyDrive/P18_hybrid_search/p18_core.py

Contents
  1. Paths and small helpers   (cached, timed)
  2. Data                      (load_beir)
  3. Evaluation                (evaluate, per_query, Results, show_failures)
  4. Retrievers                (bm25_retriever, dense_retriever)
  5. Fusion                    (rrf, weighted, tune_hybrid, hybrid)
  6. Reranking                 (rerank)
"""
import os, json, csv, time, zipfile, pickle, urllib.request

import numpy as np
import pandas as pd
import torch, bm25s, Stemmer, faiss, ir_measures
from ir_measures import nDCG, R, RR
from sentence_transformers import SentenceTransformer, CrossEncoder

# ------------------------------------------------------------------ 1. paths + helpers
BASE = '/content/drive/MyDrive/P18_hybrid_search'
CACHE = f'{BASE}/cache'        # slow results (embeddings, reranked runs) are saved here
RESULTS = f'{BASE}/results'    # tables, graphs, best settings
for folder in (CACHE, RESULTS):
    os.makedirs(folder, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def cached(name, fn):
    """Load from Drive if saved before, otherwise run fn(), save it and return it."""
    path = f'{CACHE}/{name}.pkl'
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    out = fn()
    with open(path, 'wb') as f:
        pickle.dump(out, f)
    return out


def timed(fn, n_queries):
    """Run fn() and return (result, milliseconds per query)."""
    t = time.perf_counter()
    out = fn()
    return out, 1000 * (time.perf_counter() - t) / n_queries


# ------------------------------------------------------------------ 2. data
def load_beir(name, split):
    """Download a BEIR dataset once, return (corpus, queries, qrels).
    corpus  = {doc_id: 'title + abstract'}
    queries = {query_id: 'question text'}
    qrels   = {query_id: {doc_id: relevance}}   <- the correct answers
    """
    path = f'{BASE}/data/{name}'
    if not os.path.exists(f'{path}/corpus.jsonl'):
        print(f"Downloading {name} ...")
        zip_path, _ = urllib.request.urlretrieve(
            f'https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip')
        zipfile.ZipFile(zip_path).extractall(f'{BASE}/data')

    corpus = {}
    with open(f'{path}/corpus.jsonl') as f:
        for line in f:
            d = json.loads(line)
            corpus[str(d['_id'])] = (d.get('title', '') + ' ' + d.get('text', '')).strip()

    with open(f'{path}/queries.jsonl') as f:
        all_queries = {str(q['_id']): q['text'] for q in map(json.loads, f)}

    qrels = {}
    with open(f'{path}/qrels/{split}.tsv') as f:
        for qid, did, score in list(csv.reader(f, delimiter='\t'))[1:]:
            if qid in all_queries:
                qrels.setdefault(qid, {})[did] = int(score)

    queries = {q: all_queries[q] for q in qrels}
    return corpus, queries, qrels


# ------------------------------------------------------------------ 3. evaluation
METRICS = [nDCG@10, R@100, RR@10]


def per_query(run, qrels, metric=nDCG@10):
    """Score of every query. A run is {query_id: {doc_id: score}}; missed queries count as 0."""
    rel = [ir_measures.Qrel(q, d, r) for q, docs in qrels.items() for d, r in docs.items()]
    ret = [ir_measures.ScoredDoc(q, d, float(s)) for q, docs in run.items() for d, s in docs.items()]
    scores = {q: 0.0 for q in qrels}
    for m in ir_measures.iter_calc([metric], rel, ret):
        scores[m.query_id] = m.value
    return scores


def evaluate(run, qrels):
    """Average of nDCG@10, Recall@100 and MRR@10 over all queries."""
    return {str(m): round(float(np.mean(list(per_query(run, qrels, m).values()))), 4) for m in METRICS}


class Results:
    """A results table that saves itself to Drive after every new row."""

    def __init__(self, filename):
        self.path = f'{RESULTS}/{filename}'
        self.rows = pd.read_csv(self.path).to_dict('records') if os.path.exists(self.path) else []

    def log(self, setup, run, qrels, ms, dataset='SciFact', notes=''):
        row = {'dataset': dataset, 'setup': setup, **evaluate(run, qrels),
               'ms/query': round(ms, 1), 'notes': notes}
        self.rows = [r for r in self.rows if (r['dataset'], r['setup']) != (dataset, setup)] + [row]
        pd.DataFrame(self.rows).to_csv(self.path, index=False)
        print(f"{dataset:9s} | {setup:42s} | nDCG@10 {row['nDCG@10']:.4f} | "
              f"R@100 {row['R@100']:.4f} | {row['ms/query']} ms/query")
        return row

    def table(self):
        return pd.DataFrame(self.rows)


def show_failures(run, qrels, queries, corpus, n=5):
    """Print the n queries this run handles worst, next to what it should have found."""
    scores = per_query(run, qrels)
    for q in sorted(scores, key=scores.get)[:n]:
        ranked = sorted(run.get(q, {}), key=run[q].get, reverse=True)
        should = next(d for d, r in qrels[q].items() if r > 0)
        rank = next((i + 1 for i, d in enumerate(ranked) if qrels[q].get(d, 0) > 0), None)
        print(f"Q: {queries[q]}")
        print(f"   nDCG@10 = {scores[q]:.2f} | correct doc found at rank: {rank or 'not in top 100'}")
        print(f"   got #1    : {corpus[ranked[0]][:110] if ranked else '-'}")
        print(f"   should be : {corpus[should][:110]}\n")


# ------------------------------------------------------------------ 4. retrievers
stemmer = Stemmer.Stemmer('english')


def tokenize(texts):
    """Lowercase, drop stopwords ('the', 'of'), stem words ('running' -> 'run')."""
    return bm25s.tokenize(texts, stopwords='en', stemmer=stemmer, show_progress=False)


def bm25_retriever(corpus):
    """Build a BM25 index once and return a search(queries) function."""
    ids = list(corpus)
    model = bm25s.BM25()                     # k1 = 1.5, b = 0.75
    model.index(tokenize([corpus[i] for i in ids]), show_progress=False)

    def search(queries, k=100):
        run, t = {}, time.perf_counter()
        for q, text in queries.items():
            idx, scores = model.retrieve(tokenize([text]), k=min(k, len(ids)), show_progress=False)
            run[q] = {ids[i]: float(s) for i, s in zip(idx[0], scores[0])}
        return run, 1000 * (time.perf_counter() - t) / len(queries)

    return search


def dense_retriever(corpus, name, model_name='BAAI/bge-small-en-v1.5'):
    """Embed every document once (saved to Drive), build a FAISS index, return search(queries)."""
    encoder = SentenceTransformer(model_name, device=DEVICE)
    prefix = 'Represent this sentence for searching relevant passages: ' if 'bge' in model_name else ''
    ids = list(corpus)
    emb = cached(f"{name}_{model_name.split('/')[-1]}_emb", lambda: encoder.encode(
        [corpus[i] for i in ids], batch_size=64, normalize_embeddings=True, show_progress_bar=True))
    index = faiss.IndexFlatIP(emb.shape[1])  # inner product of unit vectors = cosine similarity
    index.add(np.asarray(emb, dtype='float32'))

    def search(queries, k=100):
        run, t = {}, time.perf_counter()
        for q, text in queries.items():
            qv = encoder.encode([prefix + text], normalize_embeddings=True)
            scores, idx = index.search(np.asarray(qv, dtype='float32'), min(k, len(ids)))
            run[q] = {ids[i]: float(s) for i, s in zip(idx[0], scores[0]) if i != -1}
        return run, 1000 * (time.perf_counter() - t) / len(queries)

    return search


# ------------------------------------------------------------------ 5. fusion
def rrf(run_a, run_b, k=60):
    """Reciprocal Rank Fusion: every list gives a doc 1 / (k + its rank). Uses ranks, not scores."""
    fused = {}
    for q in run_a:
        scores = {}
        for run in (run_a, run_b):
            for rank, d in enumerate(sorted(run[q], key=run[q].get, reverse=True), start=1):
                scores[d] = scores.get(d, 0) + 1 / (k + rank)
        fused[q] = scores
    return fused


def normalise(s):
    """Squash one query's scores into 0..1 so BM25 and dense scores can be added."""
    lo, hi = min(s.values()), max(s.values())
    return {d: (v - lo) / (hi - lo) if hi > lo else 1.0 for d, v in s.items()}


def weighted(run_a, run_b, alpha):
    """(1 - alpha) * BM25 + alpha * dense.  alpha = one number, or {query_id: alpha}."""
    fused = {}
    for q in run_a:
        a = alpha[q] if isinstance(alpha, dict) else alpha
        s, d = normalise(run_a[q]), normalise(run_b[q])
        fused[q] = {doc: (1 - a) * s.get(doc, 0) + a * d.get(doc, 0) for doc in s | d}
    return fused


K_GRID = [1, 5, 10, 20, 40, 60, 80, 100]
ALPHA_GRID = [round(a, 2) for a in np.arange(0, 1.0001, 0.05)]


def tune_hybrid(b_train, d_train, train_qrels):
    """Pick RRF k and alpha on TRAIN queries (never on test). Saved to Drive, so it runs once."""
    path = f'{RESULTS}/hybrid_params.json'
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    ndcg = lambda run: evaluate(run, train_qrels)['nDCG@10']
    rrf_curve = [ndcg(rrf(b_train, d_train, k)) for k in K_GRID]
    alpha_curve = [ndcg(weighted(b_train, d_train, a)) for a in ALPHA_GRID]
    p = {'rrf_k': K_GRID[int(np.argmax(rrf_curve))],
         'alpha': ALPHA_GRID[int(np.argmax(alpha_curve))],
         'method': 'rrf' if max(rrf_curve) >= max(alpha_curve) else 'weighted',
         'rrf_curve': rrf_curve, 'alpha_curve': alpha_curve}
    with open(path, 'w') as f:
        json.dump(p, f, indent=1)
    return p


def hybrid(b_run, d_run, p):
    """The hybrid that won on train."""
    return rrf(b_run, d_run, p['rrf_k']) if p['method'] == 'rrf' else weighted(b_run, d_run, p['alpha'])


def hybrid_label(p):
    return f"Hybrid RRF (k={p['rrf_k']})" if p['method'] == 'rrf' else f"Hybrid weighted (alpha={p['alpha']})"


# ------------------------------------------------------------------ 6. reranking
RERANKERS = {'MiniLM-L6': 'cross-encoder/ms-marco-MiniLM-L-6-v2',   # small, fast
             'bge-reranker-base': 'BAAI/bge-reranker-base'}          # bigger, usually better
_rerankers = {}


def rerank(run, queries, corpus, model_name, top=50):
    """Re-score the top candidates with a cross-encoder, which reads query + document together.
    Docs below `top` keep their old order underneath, so Recall@100 is not hurt."""
    if model_name not in _rerankers:
        _rerankers[model_name] = CrossEncoder(model_name, device=DEVICE, max_length=512)
    model = _rerankers[model_name]
    out, t = {}, time.perf_counter()
    for q, docs in run.items():
        ranked = sorted(docs, key=docs.get, reverse=True)
        scores = model.predict([(queries[q], corpus[d]) for d in ranked[:top]], show_progress_bar=False)
        out[q] = dict(zip(ranked[:top], map(float, scores)))
        for i, d in enumerate(ranked[top:]):
            out[q][d] = float(min(scores)) - 1 - i
    return out, 1000 * (time.perf_counter() - t) / len(run)
