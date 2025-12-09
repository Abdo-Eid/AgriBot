#!/bin/sh

# Start llama.cpp server in background
/opt/llama.cpp/llama-b7332/llama-server \
    -m /app/models/model.gguf \
    --port 9000 \
    --host 0.0.0.0 \
    --ctx-size 4096 \
    --threads $(nproc) \
    --n-gpu-layers 0 &

# Start FastAPI (foreground)
uvicorn app:app --host 0.0.0.0 --port 7860
