# One container that runs the FastAPI backend + Streamlit frontend (for Hugging Face Spaces)
FROM python:3.11-slim

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    API_URL=http://localhost:8000
WORKDIR $HOME/app

# 1. CPU-only PyTorch (small), then the rest
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# 2. Download the two models at build time, so the app starts faster
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

# 3. App code
COPY --chown=user . .
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh

EXPOSE 7860
CMD ["./start.sh"]
