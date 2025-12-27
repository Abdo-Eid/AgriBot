# AgriBot (app)

✅ **Short summary**

AgriBot is a small FastAPI application that provides a Retrieval-Augmented Generation (RAG) search + chat interface over a FAISS product index and metadata. It serves a minimal static UI (`/`) and exposes two JSON APIs:

* `POST /search` — semantic search over product descriptions (returns nearest products and scores)
* `POST /chat` — RAG-powered chat that uses retrieved products as context and forwards the prompt to a local LLM via **Ollama OpenAI-compatible API**

The app uses:

* **Ollama embeddings** (`ibm/granite-embedding:107m-multilingual-q8_0`)
* **Ollama chat model** (`gemma3:1b`)
* **SQLite logging** (`chat_logs.db`) to store every interaction (session ID, retrieved products, prompt, response, errors)

---

## 🔧 Requirements

* Python 3.10+ (or a compatible environment)
* Install Python deps:

```bash
pip install -r requirements.txt
```

* The following files must be present inside the `app/` directory:

  * `products_index.faiss` (FAISS index)
  * `products_metadata.jsonl` (JSONL lines with product metadata)
  * `static/index.html` (simple front-end served at `/`)

---

## 🤖 Ollama Setup (Required)

AgriBot is configured to call Ollama at:

* `http://localhost:11434/v1`

### 1) Install Ollama

✅ **Linux / macOS / Windows**
Download and install from:

* [https://ollama.com](https://ollama.com)

After installation, confirm:

```bash
ollama --version
```

---

### 2) Start Ollama Server

Ollama usually runs automatically, but you can start it manually:

```bash
ollama serve
```

This starts:

* `http://localhost:11434`

---

### 3) Pull the Required Models

AgriBot needs **two models**:

✅ **Embedding model** (for FAISS RAG search)

```bash
ollama pull ibm/granite-embedding:107m-multilingual-q8_0
```

✅ **Chat model** (for AI replies)

```bash
ollama pull gemma3:1b
```

You can verify installed models:

```bash
ollama list
```

---

## ⚙️ How it works (implementation notes)

On startup the app:

* Loads the FAISS index and the JSONL product metadata
* Uses **Ollama embeddings** to embed user queries
* Searches FAISS using similarity
* Builds an Arabic prompt including relevant product contexts
* Sends the final prompt to Ollama chat model using OpenAI-compatible API
* Logs everything into SQLite (`chat_logs.db`)

### `/search`

* Accepts:

```json
{ "query": "..." }
```

* Returns nearest products (id/url/context/score)

### `/chat`

* Accepts:

```json
{ "session_id": "...", "message": "..." }
```

* The frontend generates a new `session_id` every page reload.
* The endpoint retrieves relevant products using RAG and sends context to the chat model.

---

## 🗃️ Logging (SQLite)

All chat interactions are stored in:

✅ `chat_logs.db`

The app logs:

* session_id
* user_message
* retrieved_products (before filtering)
* filtered_products
* final_prompt (sent to the model)
* ai_reply
* errors (if any)
* timestamp

---

## ▶️ Run (development)

Start the server with uvicorn from the repository root:

```bash
uvicorn app.app:app --host 0.0.0.0 --port 8000 --reload
```

Open the browser:

* [http://localhost:8000/](http://localhost:8000/)
  (serves `static/index.html`)

---

## 📡 API Usage Examples

### Search example (curl)

```bash
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{"query": "بحث عن محصول عضوي"}'
```

### Chat example (curl)

⚠️ Chat requires `session_id`:

```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "test-session-123", "message": "أريد توصية بمحاصيل مناسبة للزراعة في تربة رطبة"}'
```

Responses are JSON objects:

* Search returns:

```json
{
  "results": [
    {"id": "...", "url": "...", "context": "...", "score": 0.82}
  ]
}
```

* Chat returns:

```json
{
  "response": "..."
}
```

---

## 🛠 Troubleshooting & Tips

### ✅ Ollama errors

If the app fails to embed or chat:

1. Ensure Ollama is running:

```bash
ollama serve
```

2. Ensure required models exist:

```bash
ollama list
```

3. Pull missing models:

```bash
ollama pull ibm/granite-embedding:107m-multilingual-q8_0
ollama pull gemma3:1b
```

---

### ✅ FAISS index errors

If FAISS index can’t be read:

* Ensure `products_index.faiss` exists in `app/`
* Ensure FAISS version matches the index generation version

---

### ✅ DB logging missing

If `chat_logs.db` is not created:

* Ensure the app has write permission in its folder
* Ensure `init_db()` runs in lifespan startup

---

### ✅ Change models

To change embedding model:

Edit:

```python
embedder = "ibm/granite-embedding:107m-multilingual-q8_0"
```

To change chat model:

Edit:

```python
model="gemma3:1b"
```

---

## 🔒 Security

This server is not production hardened. If deploying:

* Restrict CORS origins (do not allow `*`)
* Add rate limiting
* Secure access to `/chat` if exposed publicly
* Protect any external model keys (if using non-local LLM APIs)

---

## ✅ Quick Start Checklist

1. Install requirements:

```bash
pip install -r requirements.txt
```

2. Install and run Ollama:

```bash
ollama serve
```

3. Pull models:

```bash
ollama pull ibm/granite-embedding:107m-multilingual-q8_0
ollama pull gemma3:1b
```

4. Run FastAPI:

```bash
uvicorn app.app:app --reload
```

5. Open UI:

* [http://localhost:8000/](http://localhost:8000/)
