"""
retrieval.py - finds the passages that best answer a question.

Same ideas as p18_core.py from the experiments, but over chunks of uploaded PDFs:
  bm25          keyword search        (matches exact words)
  dense         meaning search        (bge-small vectors + FAISS)
  hybrid        both, merged with RRF (Reciprocal Rank Fusion)
  hybrid_rerank hybrid, then a cross-encoder re-reads the top 50 with the question
"""
import os
import numpy as np
import torch
import faiss
import bm25s
import Stemmer
from sentence_transformers import SentenceTransformer, CrossEncoder

EMB_MODEL = 'BAAI/bge-small-en-v1.5'
QUERY_PREFIX = 'Represent this sentence for searching relevant passages: '   # bge was trained with this
RERANK_MODEL = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
RRF_K = int(os.getenv('RRF_K', '60'))   # set this to the k Notebook 1 chose
CANDIDATES = 50                          # passages each retriever hands to fusion / reranking
METHODS = ('hybrid_rerank', 'hybrid', 'dense', 'bm25')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

_stemmer = Stemmer.Stemmer('english')
_models = {}


def load_models():
    """Load both neural models once (slow), then reuse them for every request."""
    if not _models:
        _models['encoder'] = SentenceTransformer(EMB_MODEL, device=DEVICE)
        _models['reranker'] = CrossEncoder(RERANK_MODEL, device=DEVICE, max_length=512)
    return _models['encoder'], _models['reranker']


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
        self.encoder, self.reranker = load_models()
        texts = [c['text'] for c in chunks]

        self.bm25 = bm25s.BM25()                      # keyword index
        self.bm25.index(tokenize(texts), show_progress=False)

        emb = self.encoder.encode(texts, batch_size=64, normalize_embeddings=True)
        self.faiss = faiss.IndexFlatIP(emb.shape[1])  # inner product of unit vectors = cosine similarity
        self.faiss.add(np.asarray(emb, dtype='float32'))

    def _bm25(self, question, k):
        k = min(k, len(self.chunks))
        ids, scores = self.bm25.retrieve(tokenize([question]), k=k, show_progress=False)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0])]

    def _dense(self, question, k):
        k = min(k, len(self.chunks))
        qv = self.encoder.encode([QUERY_PREFIX + question], normalize_embeddings=True)
        scores, ids = self.faiss.search(np.asarray(qv, dtype='float32'), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def _rerank(self, question, candidates):
        if not candidates:
            return []
        pairs = [(question, self.chunks[i]['text']) for i, _ in candidates]
        scores = self.reranker.predict(pairs, batch_size=32, show_progress_bar=False)
        return sorted(((i, float(s)) for (i, _), s in zip(candidates, scores)), key=lambda x: -x[1])

    def search(self, question, method='hybrid_rerank', k=5):
        """Returns the best k chunks as [(chunk_index, score), ...]."""
        if method not in METHODS:
            raise ValueError(f'Unknown method: {method}')
        if method == 'bm25':
            hits = self._bm25(question, CANDIDATES)
        elif method == 'dense':
            hits = self._dense(question, CANDIDATES)
        else:
            hits = rrf([self._bm25(question, CANDIDATES), self._dense(question, CANDIDATES)])[:CANDIDATES]
            if method == 'hybrid_rerank':
                hits = self._rerank(question, hits)
        return hits[:k]
