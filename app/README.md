# AgriBot (app)

✅ **Short summary**

AgriBot is a small FastAPI application that provides a Retrieval-Augmented Generation (RAG) search + chat interface over a FAISS product index and metadata. It serves a minimal static UI (`/`) and exposes two JSON APIs:

-   `POST /search` — semantic search over product descriptions (returns nearest products and scores)
-   `POST /chat` — RAG-powered chat that uses retrieved products as context and forwards the prompt to a local LLM (Ollama/compatible OpenAI-like API)

---

## 🔧 Requirements

-   Python 3.10+ (or a compatible environment)
-   Install Python deps:

```bash
pip install -r requirements.txt
```

-   The following files must be present inside the `app/` directory:

    -   `products_index.faiss` (FAISS index)
    -   `products_metadata.jsonl` (JSONL lines with product metadata)
    -   `static/index.html` (simple front-end served at `/`)

-   A local LLM server that supports an OpenAI-compatible API (the app is configured to call Ollama at `http://localhost:11434/v1`). Adjust the `OpenAI(base_url=..., api_key=...)` settings in `app.py` if you use a different host or need an API key.

---

## ⚙️ How it works (implementation notes)

-   On startup the app loads the FAISS index and the JSONL metadata and initializes an embedding model (`ibm-granite/granite-embedding-107m-multilingual`) using `sentence-transformers`.
-   `/search`:
    -   Accepts `{ "query": "..." }` and returns nearest products by embedding and FAISS similarity score.
-   `/chat`:
    -   Accepts `{ "message": "..." }`. It runs `rag_search` to retrieve relevant products, builds an Arabic prompt that includes product descriptions and links, then sends the prompt + a system message to the LLM and returns the model’s reply.

> Note: The chat prompt and system prompt are in Arabic; the RAG context includes `context` and `url` from the product metadata.

---

## ▶️ Run (development)

Start the server with uvicorn from the repository root:

```bash
# from project root or from the app/ dir
uvicorn app.app:app --host 0.0.0.0 --port 8000 --reload
```

Open the browser: `http://localhost:8000/` (served `static/index.html`).

---

## 📡 API Usage Examples

Search example (curl):

```bash
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{"query": "بحث عن محصول عضوي"}'
```

Chat example (curl):

```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"message": "أريد توصية بمحاصيل مناسبة للزراعة في تربة رطبة"}'
```

Responses are JSON objects, e.g. search returns `{"results": [{"id":..., "url":..., "context":..., "score":...}, ...]}` and chat returns `{"response": "..."}`.

---

## 🛠 Troubleshooting & Tips

-   If the app fails on startup complaining the FAISS index cannot be read, ensure `products_index.faiss` is in `app/` and was generated with FAISS compatible with the installed faiss package.
-   If embeddings are slow, confirm `sentence-transformers` can download the model or provide a local model cache.
-   If the LLM call fails, ensure your local LLM server (Ollama or compatible) is running at the configured URL and is reachable.
-   To change models or the base LLM URL, edit the `client = OpenAI(...)` line in `app.py`.

---

## 🔒 Security

-   The server is not production hardened. If deploying, secure CORS, enable sensible rate limiting, and protect the LLM endpoint credentials.

---

If you want, I can also add example Postman/HTTPie snippets, or a short section describing how to (re)build the FAISS index from source metadata — tell me and I’ll add it. 🚀
