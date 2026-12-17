"""
retrieval.py - finds the passages that best answer a question.

Same ideas as p18_core.py from the experiments, but over chunks of uploaded PDFs:
  bm25          keyword search        (matches exact words)
  dense         meaning search        (bge-small vectors + FAISS)
  hybrid        both, merged with RRF (Reciprocal Rank Fusion)
  hybrid_rerank hybrid, then a cross-encoder re-reads the top 50 with the question

Models run through FastEmbed (ONNX) instead of PyTorch: same bge-small model,
but a few hundred MB lighter, so the backend fits on a free 512 MB server.
"""
import os
import numpy as np
import faiss
import bm25s
import Stemmer
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

EMB_MODEL = 'BAAI/bge-small-en-v1.5'
QUERY_PREFIX = 'Represent this sentence for searching relevant passages: '   # bge was trained with this
RERANK_MODEL = 'Xenova/ms-marco-MiniLM-L-6-v2'                               # ONNX copy of the MiniLM reranker
RRF_K = int(os.getenv('RRF_K', '60'))          # set to the k Notebook 1 chose (5)
RERANKER_ON = os.getenv('ENABLE_RERANKER', '1') == '1'   # switched off on the free server to save memory
MODEL_DIR = os.getenv('MODEL_DIR', 'models_cache')       # models are downloaded here once
CANDIDATES = 50                                # passages each retriever hands to fusion / reranking
METHODS = ('hybrid', 'hybrid_rerank', 'dense', 'bm25')

_stemmer = Stemmer.Stemmer('english')
_models = {}


def load_models():
    """Load the models once (slow), then reuse them for every request."""
    if 'encoder' not in _models:
        _models['encoder'] = TextEmbedding(EMB_MODEL, cache_dir=MODEL_DIR)
    if RERANKER_ON and 'reranker' not in _models:
        _models['reranker'] = TextCrossEncoder(RERANK_MODEL, cache_dir=MODEL_DIR)
    return _models['encoder'], _models.get('reranker')


def embed(texts):
    """Texts -> unit-length vectors (so inner product = cosine similarity)."""
    encoder, _ = load_models()
    vecs = np.array(list(encoder.embed(texts, batch_size=16)), dtype='float32')
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def tokenize(texts):
    """Lowercase, drop stopwords ('the', 'of'), stem ('running' -> 'run')."""
    return bm25s.tokenize(texts, stopwords='en', stemmer=_stemmer, show_progress=False)


def rrf(result_lists, k=RRF_K):
    """Each list gives a chunk 1 / (k + rank). Only ranks matter, so different score scales don't clash."""
    scores = {}
    for hits in result_lists:
        for rank, (i, _) in enumerate(hits, start=1):
            scores[i] = scores.get(i, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


class SearchIndex:
    """All the search structures for one set of uploaded PDFs."""

    def __init__(self, chunks):
        self.chunks = chunks
        texts = [c['text'] for c in chunks]

        self.bm25 = bm25s.BM25()                      # keyword index
        self.bm25.index(tokenize(texts), show_progress=False)

        emb = embed(texts)
        self.faiss = faiss.IndexFlatIP(emb.shape[1])  # vector index
        self.faiss.add(emb)

    def _bm25(self, question, k):
        k = min(k, len(self.chunks))
        ids, scores = self.bm25.retrieve(tokenize([question]), k=k, show_progress=False)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0])]

    def _dense(self, question, k):
        k = min(k, len(self.chunks))
        scores, ids = self.faiss.search(embed([QUERY_PREFIX + question]), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def _rerank(self, question, candidates):
        _, reranker = load_models()
        if not candidates:
            return []
        scores = list(reranker.rerank(question, [self.chunks[i]['text'] for i, _ in candidates], batch_size=16))
        return sorted(((i, float(s)) for (i, _), s in zip(candidates, scores)), key=lambda x: -x[1])

    def search(self, question, method='hybrid', k=5):
        """Returns the best k chunks as [(chunk_index, score), ...]."""
        if method not in METHODS:
            raise ValueError(f'Unknown method: {method}')
        if method == 'hybrid_rerank' and not RERANKER_ON:
            raise ValueError('The reranker is switched off on this server. Use "hybrid".')
        if method == 'bm25':
            hits = self._bm25(question, CANDIDATES)
        elif method == 'dense':
            hits = self._dense(question, CANDIDATES)
        else:
            hits = rrf([self._bm25(question, CANDIDATES), self._dense(question, CANDIDATES)])[:CANDIDATES]
            if method == 'hybrid_rerank':
                hits = self._rerank(question, hits)
        return hits[:k]


if __name__ == '__main__':
    # "python -m backend.retrieval" downloads the models ahead of time (used in the Render build step)
    load_models()
    print('Models ready in', MODEL_DIR)
