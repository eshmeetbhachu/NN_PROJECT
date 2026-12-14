"""
llm.py - writes the final answer from the retrieved passages (Groq API).

The LLM only sees the numbered passages, must cite them as [1], [2], ...
and must say a fixed "not found" sentence when the passages don't contain the answer.
That keeps answers grounded and reduces made-up facts (hallucination).
"""
import os
import requests

GROQ_URL = 'https://api.groq.com/openai/v1/chat/completions'
NOT_FOUND = 'I could not find this in the uploaded papers.'

SYSTEM_PROMPT = (
    'You are a research assistant. Answer the question using ONLY the numbered passages below. '
    'Cite every claim with its passage number in square brackets, like [2]. '
    'If the question could mean different things, say so and answer each meaning with citations. '
    f'If the passages do not contain the answer, reply with exactly: "{NOT_FOUND}" and nothing else. '
    'Be concise.'
)


class LLMError(Exception):
    pass


def answer(question, passages):
    """passages = [{'text', 'file', 'page'}, ...]  ->  (answer_text, found)"""
    api_key = os.getenv('GROQ_API_KEY')
    if not api_key:
        raise LLMError('GROQ_API_KEY is not set, so no written answer. Sources are still shown.')

    context = '\n\n'.join(f"[{n}] ({p['file']}, page {p['page']})\n{p['text']}"
                          for n, p in enumerate(passages, start=1))
    try:
        resp = requests.post(
            GROQ_URL,
            headers={'Authorization': f'Bearer {api_key}'},
            json={'model': os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile'),
                  'temperature': 0.2,
                  'messages': [{'role': 'system', 'content': SYSTEM_PROMPT},
                               {'role': 'user', 'content': f'Passages:\n{context}\n\nQuestion: {question}'}]},
            timeout=60)
        resp.raise_for_status()
        text = resp.json()['choices'][0]['message']['content'].strip()
    except Exception as e:
        raise LLMError(f'LLM call failed: {e}')

    found = NOT_FOUND.lower() not in text.lower()[:len(NOT_FOUND) + 10]
    return text, found
