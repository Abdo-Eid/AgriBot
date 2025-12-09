FROM python:3.12-slim

# -------------------------------------------------------------
# Install minimal system dependencies
# -------------------------------------------------------------
RUN apt-get update && apt-get install -y wget unzip \
    && rm -rf /var/lib/apt/lists/*

# -------------------------------------------------------------
# Install llama.cpp prebuilt binaries
# -------------------------------------------------------------
WORKDIR /opt/llama.cpp

RUN wget https://github.com/ggml-org/llama.cpp/releases/download/b7332/llama-b7332-bin-ubuntu-x64.tar.gz \
    && tar -xzf llama-b7332-bin-ubuntu-x64.tar.gz \
    && rm llama-b7332-bin-ubuntu-x64.tar.gz

# -------------------------------------------------------------
# Create non-root user (required for Hugging Face Spaces)
# -------------------------------------------------------------
RUN useradd -m -u 1000 user
USER user

ENV PATH="/home/user/.local/bin:$PATH"

WORKDIR /app

# Copy entire app folder at once
COPY --chown=user app /app

# -------------------------------------------------------------
RUN python -m pip install --upgrade pip
RUN python -m pip install --upgrade setuptools
RUN python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# -------------------------------------------------------------
# Download YOUR model directly inside the container
RUN mkdir -p /app/models

# RUN wget -O /app/models/model.gguf \
#     https://huggingface.co/unsloth/gemma-3-270m-it-GGUF/resolve/main/gemma-3-270m-it-Q6_K.gguf
COPY --chown=user /models/model.gguf /app/models/model.gguf

USER root

RUN apt-get update && apt-get install -y libcurl4 && rm -rf /var/lib/apt/lists/*

USER user

# -------------------------------------------------------------
# Copy entrypoint script
COPY --chown=user entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# -------------------------------------------------------------
# Expose ports
# -------------------------------------------------------------
EXPOSE 9000
EXPOSE 7860

# -------------------------------------------------------------
# Start llama.cpp server + FastAPI
# -------------------------------------------------------------
ENTRYPOINT ["/entrypoint.sh"]
