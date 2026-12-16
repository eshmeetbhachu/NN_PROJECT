"""
app.py - the Streamlit web interface.

It holds no AI models. It only talks to the FastAPI backend through 2 calls:
  POST /upload  send PDFs, get a session_id back
  POST /ask     send a question, get an answer + sources back
Think of it as the waiter: it takes the order and serves the dish; the backend is the kitchen.

Run locally (backend must be running):   streamlit run frontend/app.py
"""
import os

import requests
import streamlit as st

API_URL = os.getenv('API_URL', 'http://localhost:8000')
MAX_FILES, MAX_MB = 5, 20
METHODS = {   # label shown to the user -> name the API expects
    'Hybrid + Reranker (best)': 'hybrid_rerank',
    'Hybrid (BM25 + Dense, RRF)': 'hybrid',
    'Dense (meaning search)': 'dense',
    'BM25 (keyword search)': 'bm25',
}

st.set_page_config(page_title='Hybrid Search Research Assistant', page_icon='🔎', layout='wide')


# ------------------------------------------------------------------ talking to the backend
def backend_ok():
    try:
        return requests.get(f'{API_URL}/health', timeout=3).json().get('status') == 'ok'
    except Exception:
        return False


def call_upload(files):
    payload = [('files', (f.name, f.getvalue(), 'application/pdf')) for f in files]
    r = requests.post(f'{API_URL}/upload', files=payload, timeout=600)
    if r.status_code != 200:
        raise RuntimeError(r.json().get('detail', 'Upload failed'))
    return r.json()


def call_ask(session_id, question, method, top_k):
    r = requests.post(f'{API_URL}/ask', json={'session_id': session_id, 'question': question,
                                              'method': method, 'top_k': top_k}, timeout=180)
    body = r.json()
    if r.status_code == 502:      # LLM failed, but sources came back
        return body, body.get('detail')
    if r.status_code != 200:
        raise RuntimeError(body.get('detail', 'Request failed'))
    return body, None


def show_sources(sources):
    for s in sources:
        with st.expander(f"[{s['n']}]  {s['file']}  ·  page {s['page']}  ·  score {s['score']:.3f}"):
            st.write(s['text'])


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header('Settings')
    method_label = st.radio('Retrieval method', list(METHODS))
    top_k = st.slider('Passages given to the AI', 3, 8, 5)
    st.divider()
    if backend_ok():
        st.success('Backend: online')
    else:
        st.error('Backend: offline or still starting (models take ~1 min to load). Refresh in a moment.')
    st.caption('How it works: your PDFs are split into page-level passages. BM25 finds passages with the '
               'same words, dense search finds passages with the same meaning, RRF merges both lists and a '
               'reranker re-reads the best ones. The AI then answers only from those passages, with citations.')

# ------------------------------------------------------------------ main page
st.title('🔎 Hybrid Search Research Assistant')
st.caption('Upload research papers, ask a question, and get an answer with page-level citations.')

st.subheader('1. Upload papers')
files = st.file_uploader(f'PDF files (up to {MAX_FILES}, max {MAX_MB} MB each)', type='pdf',
                         accept_multiple_files=True)

if st.button('Index papers', type='primary', disabled=not files):
    too_big = [f.name for f in files if f.size > MAX_MB * 1024 * 1024]
    if len(files) > MAX_FILES:
        st.error(f'Please choose at most {MAX_FILES} PDFs.')
    elif too_big:
        st.error(f"Too large (over {MAX_MB} MB): {', '.join(too_big)}")
    else:
        with st.spinner('Reading and indexing papers ...'):
            try:
                info = call_upload(files)
                st.session_state.session_id = info['session_id']
                st.session_state.info = info
            except Exception as e:
                st.error(f'Could not index the papers: {e}')

if 'info' in st.session_state:
    info = st.session_state.info
    st.success(f"Indexed {len(info['files'])} paper(s) into {info['n_chunks']} passages "
               f"in {info['index_seconds']} s: {', '.join(info['files'])}")

st.subheader('2. Ask a question')
if 'session_id' not in st.session_state:
    st.info('Upload and index at least one PDF first.')
    st.stop()

with st.form('ask'):
    question = st.text_input('Your question', placeholder='e.g. Which optimizer was used for training?')
    compare = st.checkbox('Also compare all 4 retrieval methods (sources only)')
    submitted = st.form_submit_button('Ask')

if submitted:
    if not question.strip():
        st.warning('Please type a question.')
        st.stop()
    with st.spinner('Searching and writing the answer ...'):
        try:
            res, llm_error = call_ask(st.session_state.session_id, question, METHODS[method_label], top_k)
        except Exception as e:
            st.error(f'{e}')
            if 'Session not found' in str(e):
                del st.session_state['session_id']
            st.stop()

    st.subheader('Answer')
    if llm_error:
        st.warning(f'{llm_error} The retrieved passages are shown below.')
    elif not res['found']:
        st.warning(res['answer'])
        st.caption('The papers do not seem to contain this. The closest passages are below.')
    else:
        st.markdown(res['answer'])
    st.caption(f"Method: {method_label} · Retrieval: {res['retrieval_ms']:.0f} ms · "
               f"Answer: {res['llm_ms']:.0f} ms")

    st.subheader('Sources')
    show_sources(res['sources'])

    if compare:
        st.subheader('Retrieval methods side by side (top 3 passages each)')
        cols = st.columns(len(METHODS))
        for col, (label, method) in zip(cols, METHODS.items()):
            with col:
                st.markdown(f'**{label}**')
                try:
                    r, _ = call_ask(st.session_state.session_id, question, method, 3)
                    st.caption(f"{r['retrieval_ms']:.0f} ms")
                    for s in r['sources']:
                        st.caption(f"[{s['n']}] {s['file']} p.{s['page']}: {s['text'][:140]}…")
                except Exception as e:
                    st.error(str(e))
