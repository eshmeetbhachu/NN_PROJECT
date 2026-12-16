#!/bin/sh
# Starts both parts inside one container:
#   backend  (FastAPI)   on port 8000, only reachable inside the container
#   frontend (Streamlit) on port 7860, the public port Hugging Face Spaces shows
uvicorn backend.main:app --host 0.0.0.0 --port 8000 &

exec streamlit run frontend/app.py \
  --server.address 0.0.0.0 \
  --server.port 7860 \
  --server.headless true \
  --server.enableXsrfProtection false \
  --server.enableCORS false
