"""
ingest.py - turns an uploaded PDF into small, page-numbered text chunks.

Why chunks? A whole paper is too long to search or to give to the LLM.
We cut every page into ~200-word pieces that overlap by 40 words, so a sentence
that falls on a cut still appears whole in one of the pieces.
Each chunk remembers its file name and page number, which is what the citations show.
"""
import pymupdf  # PyMuPDF: reads the text out of PDF pages

CHUNK_WORDS = 200   # words per chunk
OVERLAP = 40        # words shared by neighbouring chunks
MIN_WORDS = 20      # drop tiny leftover pieces at the end of a page


def extract_chunks(pdf_bytes, file_name):
    """PDF bytes -> [{'text': ..., 'file': ..., 'page': ...}, ...]"""
    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype='pdf')
    except Exception:
        raise ValueError(f'{file_name} is not a readable PDF')

    chunks = []
    with doc:
        for page_no, page in enumerate(doc, start=1):
            words = page.get_text().split()
            for start in range(0, len(words), CHUNK_WORDS - OVERLAP):
                piece = words[start:start + CHUNK_WORDS]
                if len(piece) >= MIN_WORDS or start == 0:
                    chunks.append({'text': ' '.join(piece), 'file': file_name, 'page': page_no})
                if start + CHUNK_WORDS >= len(words):
                    break

    if not chunks:
        raise ValueError(f'No text found in {file_name} (scanned PDFs need OCR first)')
    return chunks
