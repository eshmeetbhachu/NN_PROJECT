"""
eval_answers.py - tests the whole running app (retrieval + answers) through its API.

What it checks, for every question and every retrieval method:
  present questions   -> did retrieval find the right passage in the top 5? (hit@5)
                         does the answer contain the right fact?             (answer accuracy)
                         does the answer cite its sources like [1]?          (citation rate)
  absent questions    -> does the app say "not found" instead of inventing?  (refusal accuracy)
  ambiguous questions -> do sources come from 2+ papers? + a 1-3 score you give by hand

How to run (backend must already be running on port 8000):
    python eval/eval_answers.py
Outputs: eval/eval_results.csv (every answer) and eval/eval_summary.csv (one row per method)
"""
import json
import os
import re
import time
import urllib.request

import pandas as pd
import requests

API = os.getenv('API_URL', 'http://localhost:8000')
HERE = os.path.dirname(os.path.abspath(__file__))
PAPERS_DIR = os.path.join(HERE, 'papers')
METHODS = ['bm25', 'dense', 'hybrid', 'hybrid_rerank']
PAUSE = 2.5   # seconds between questions, to stay under the free Groq rate limit


def norm(text):
    """Lowercase and remove spaces, so 'L = 24' and 'L=24' match."""
    return re.sub(r'\s+', '', (text or '').lower())


def download_papers(papers):
    """The PDFs are not stored in GitHub; download them from arXiv the first time."""
    os.makedirs(PAPERS_DIR, exist_ok=True)
    for name, url in papers.items():
        path = os.path.join(PAPERS_DIR, name)
        if not os.path.exists(path):
            print(f'Downloading {name} ...')
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as r, open(path, 'wb') as f:
                f.write(r.read())


def upload(papers):
    files = [('files', (name, open(os.path.join(PAPERS_DIR, name), 'rb'), 'application/pdf')) for name in papers]
    r = requests.post(f'{API}/upload', files=files, timeout=600)
    r.raise_for_status()
    info = r.json()
    print(f"Indexed {len(info['files'])} papers into {info['n_chunks']} chunks in {info['index_seconds']}s")
    return info['session_id']


RETRY_WAITS = [5, 10, 20, 40, 60, 60]   # seconds to wait before each retry after a 429


def ask(session_id, question, method):
    for attempt in range(len(RETRY_WAITS) + 1):
        r = requests.post(f'{API}/ask', json={'session_id': session_id, 'question': question,
                                              'method': method, 'top_k': 5}, timeout=120)
        body = r.json()
        if r.status_code not in (200, 502):    # 502 = LLM failed, sources still returned
            raise RuntimeError(body.get('detail'))
        rate_limited = r.status_code == 502 and '429' in str(body.get('detail', ''))
        if not rate_limited or attempt == len(RETRY_WAITS):
            return body
        wait = RETRY_WAITS[attempt]
        print(f'    rate limited (429), retrying in {wait}s ...')
        time.sleep(wait)


def score(q, res):
    sources = res.get('sources', [])
    answer = res.get('answer') or ''
    row = {'id': q['id'], 'type': q['type'], 'question': q['question'], 'answer': answer,
           'found': res.get('found'), 'source_pages': '; '.join(f"{s['file']} p{s['page']}" for s in sources),
           'retrieval_ms': res.get('retrieval_ms'), 'llm_error': res.get('detail', '')}
    if q['type'] == 'present':
        row['retrieval_hit'] = any(norm(q['evidence']) in norm(s['text']) for s in sources)
        row['right_file_top1'] = bool(sources) and sources[0]['file'] == q['expected_file']
        row['answer_correct'] = any(norm(a) in norm(answer) for a in q['answer_any'])
        row['cited'] = bool(re.search(r'\[\d+\]', answer))
    elif q['type'] == 'absent':
        row['refused_correctly'] = res.get('found') is False
    else:
        row['sources_from_2plus_papers'] = len({s['file'] for s in sources}) >= 2
        row['manual_score_1to3'] = ''   # fill in by hand using the rubric in test_questions.json
    return row


def main():
    spec = json.load(open(os.path.join(HERE, 'test_questions.json')))
    download_papers(spec['papers'])
    session_id = upload(spec['papers'])

    rows = []
    for method in METHODS:
        print(f'\n=== {method} ===')
        for q in spec['questions']:
            res = ask(session_id, q['question'], method)
            row = {'method': method, **score(q, res)}
            rows.append(row)
            print(f"{q['id']:3s} found={row['found']!s:5s} | {row['answer'][:80]!r}")
            time.sleep(PAUSE)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, 'eval_results.csv'), index=False)

    present, absent = df[df['type'] == 'present'], df[df['type'] == 'absent']
    ambiguous = df[df['type'] == 'ambiguous']
    summary = pd.DataFrame({
        'retrieval hit@5 (present)': present.groupby('method')['retrieval_hit'].mean(),
        'right paper at #1 (present)': present.groupby('method')['right_file_top1'].mean(),
        'answer accuracy (present)': present.groupby('method')['answer_correct'].mean(),
        'citation rate (present)': present.groupby('method')['cited'].mean(),
        'refusal accuracy (absent)': absent.groupby('method')['refused_correctly'].mean(),
        'multi-paper sources (ambiguous)': ambiguous.groupby('method')['sources_from_2plus_papers'].mean(),
        'avg retrieval ms': df.groupby('method')['retrieval_ms'].mean(),
    }).reindex(METHODS).round(3)
    summary.to_csv(os.path.join(HERE, 'eval_summary.csv'))

    print('\n' + summary.to_string())
    print('\nSaved eval/eval_results.csv and eval/eval_summary.csv')
    print('Last step: open eval_results.csv and fill manual_score_1to3 for the ambiguous rows (rubric in test_questions.json).')
    if df['llm_error'].astype(bool).any():
        print('Note: some LLM calls failed (see the llm_error column). Answer columns for those rows are empty.')


if __name__ == '__main__':
    main()
