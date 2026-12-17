"""
main.py - the FastAPI backend. The frontend talks only to these 3 endpoints:

  GET  /health   is the server alive?
  POST /upload   PDFs in -> chunks -> search index -> session_id out
  POST /ask      session_id + question -> retrieved sources + cited answer

Run from the repo root:   uvicorn backend.main:app --port 8000
Interactive test page:    http://localhost:8000/docs
"""
import time
import uuid
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

load_dotenv()   # reads GROQ_API_KEY, GROQ_MODEL, RRF_K from a local .env file (never committed)

from .ingest import extract_chunks                       # noqa: E402
from .retrieval import METHODS, RERANKER_ON, SearchIndex, load_models  # noqa: E402
from .llm import LLMError, answer                         # noqa: E402

MAX_FILES = 5
MAX_MB = 20
MAX_SESSIONS = 20   # keep memory bounded: oldest session is dropped first

SESSIONS = {}       # {session_id: SearchIndex}, in memory only (lost on restart)


@asynccontextmanager
async def lifespan(app):
    load_models()   # load the models once when the server starts, not on the first request
    yield


app = FastAPI(title='P18 Hybrid Search Research Assistant API', version='1.0', lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])


class AskRequest(BaseModel):
    session_id: str
    question: str
    method: str = 'hybrid'
    top_k: int = 5


@app.get('/health')
def health():
    return {'status': 'ok', 'reranker': RERANKER_ON}


@app.post('/upload')
def upload(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, 'Please upload at least one PDF.')
    if len(files) > MAX_FILES:
        raise HTTPException(400, f'Please upload at most {MAX_FILES} PDFs.')

    chunks, names = [], []
    for f in files:
        if not (f.filename or '').lower().endswith('.pdf'):
            raise HTTPException(400, f'{f.filename} is not a PDF.')
        data = f.file.read()
        if len(data) > MAX_MB * 1024 * 1024:
            raise HTTPException(413, f'{f.filename} is larger than {MAX_MB} MB.')
        try:
            chunks += extract_chunks(data, f.filename)
        except ValueError as e:
            raise HTTPException(400, str(e))
        names.append(f.filename)

    t = time.perf_counter()
    index = SearchIndex(chunks)
    index_seconds = round(time.perf_counter() - t, 2)

    if len(SESSIONS) >= MAX_SESSIONS:
        SESSIONS.pop(next(iter(SESSIONS)))
    session_id = uuid.uuid4().hex
    SESSIONS[session_id] = index
    return {'session_id': session_id, 'files': names, 'n_chunks': len(chunks), 'index_seconds': index_seconds}


@app.post('/ask')
def ask(req: AskRequest):
    if req.session_id not in SESSIONS:
        raise HTTPException(404, 'Session not found. Please upload the PDFs again.')
    question = req.question.strip()
    if not question:
        raise HTTPException(400, 'Please type a question.')
    if req.method not in METHODS:
        raise HTTPException(400, f'Unknown method. Use one of: {", ".join(METHODS)}.')
    if not 3 <= req.top_k <= 8:
        raise HTTPException(400, 'top_k must be between 3 and 8.')

    index = SESSIONS[req.session_id]
    t = time.perf_counter()
    try:
        hits = index.search(question, req.method, req.top_k)
    except ValueError as e:
        raise HTTPException(400, str(e))
    retrieval_ms = round(1000 * (time.perf_counter() - t), 1)

    sources = [{'n': n, 'file': index.chunks[i]['file'], 'page': index.chunks[i]['page'],
                'text': index.chunks[i]['text'], 'score': round(score, 4)}
               for n, (i, score) in enumerate(hits, start=1)]
    result = {'answer': None, 'found': bool(sources), 'sources': sources, 'method': req.method,
              'retrieval_ms': retrieval_ms, 'llm_ms': 0.0}

    t = time.perf_counter()
    try:
        text, found = answer(question, [index.chunks[i] for i, _ in hits])
    except LLMError as e:
        # 502 = the LLM failed, but the sources are still useful, so send them with the error
        return JSONResponse(status_code=502, content={'detail': str(e), **result})
    result.update(answer=text, found=found, llm_ms=round(1000 * (time.perf_counter() - t), 1))
    return result
