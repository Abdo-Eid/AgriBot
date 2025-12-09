from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
from openai import OpenAI

from contextlib import asynccontextmanager
import logging
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ----------------------------------------
# Paths
# ----------------------------------------
FAISS_INDEX_PATH = "products_index.faiss"
METADATA_PATH = "products_metadata.jsonl"

STATIC_DIR = Path(__file__).parent / "static"

# ----------------------------------------
# Globals (initialized in lifespan)
# ----------------------------------------
faiss_index = None
products_metadata = []
embedder = None

# ----------------------------------------
# Lifespan Loader (replaces deprecated on_event)
# ----------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global faiss_index, products_metadata, embedder

    logger.info("🔄 Loading FAISS index...")
    faiss_index = faiss.read_index(FAISS_INDEX_PATH)

    logger.info("🔄 Loading product metadata (JSONL)...")
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        products_metadata = [json.loads(line) for line in f]
    logger.info(f"✅ Loaded {len(products_metadata)} products")

    logger.info("🔄 Loading embedding model...")
    embedder = SentenceTransformer("ibm-granite/granite-embedding-107m-multilingual")

    logger.info("🚀 RAG System Ready")
    yield

    logger.info("🔻 Shutting down application...")

# ----------------------------------------
# FastAPI App
# ----------------------------------------
app = FastAPI(lifespan=lifespan)

# llama.cpp or Ollama client (currently Ollama as you requested)
client = OpenAI(base_url="http://localhost:11434/v1", api_key="")

# ----------------------------------------
# CORS
# ----------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------------------
# Static Files
# ----------------------------------------
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# ----------------------------------------
# Models
# ----------------------------------------
class ChatRequest(BaseModel):
    message: str

class SearchRequest(BaseModel):
    query: str

# ----------------------------------------
# Routes: Website
# ----------------------------------------
@app.get("/", response_class=HTMLResponse)
def serve_html():
    index_path = STATIC_DIR / "index.html"
    return index_path.read_text(encoding="utf-8")

# ----------------------------------------
# RAG Helper
# ----------------------------------------
def rag_search(query: str, k: int = 2):
    """Embed → Search FAISS → Return product metadata + score"""

    query_emb = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(query_emb)

    D, I = faiss_index.search(query_emb, k)

    results = []
    for idx, score in zip(I[0], D[0]):
        if idx == -1:
            continue

        meta = products_metadata[idx]

        results.append({
            "id": meta["id"],
            "url": meta.get("url"),
            "context": meta.get("context"),   # full contextual description
            # "price": meta.get("price"),
            # "price_currency": meta.get("price_currency"),
            # "price_range": meta.get("price_range"),  # nested dict
            "score": float(score)
        })

    return results

# ----------------------------------------
# Endpoint: Search (RAG)
# ----------------------------------------
@app.post("/search")
def search_endpoint(req: SearchRequest):
    query = req.query.strip()
    if not query:
        return {"results": []}

    results = rag_search(query)
    return {"results": results}

# ----------------------------------------
# Endpoint: Chat (still using Ollama)
# ----------------------------------------
def build_rag_prompt(user_message: str, products: list):
    """
    Build an Arabic RAG prompt that represents the product metadata accurately.
    """
    if not products:
        context_text = ""
    else:
        context_text = "المنتجات ذات الصلة:\n"
        for p in products:
            context_text += (
                f"- **الوصف**:\n{p['context']}\n"
                f"- **الرابط**: [اضغط هنا لفتح المنتج]({p['url']})\n\n"
            )

    final_prompt = (
        context_text +
        f"سؤال المستخدم:\n{user_message}\n"
    )

    return final_prompt


system_prompt = (
        "أنت مساعد ذكي متخصص في مساعدة العملاء داخل متجر إلكتروني.\n"
        "إذا لم تكن هناك منتجات ذات صلة، أجب بشكل طبيعي.\n"
        "إذا كانت هناك منتجات ذات صلة، قم باقتراحها بناءً على الوصف والرابط.\n\n"
    )

@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    user_message = req.message.strip()

    if not user_message:
        return {"response": "من فضلك اكتب رسالة للبدء."}

    # Step 1 — retrieve products using RAG
    products = rag_search(user_message)

    # Step 2 — build RAG-enhanced prompt
    final_prompt = build_rag_prompt(user_message, products)

    try:
        # Step 3 — send context + system prompt to LLM
        response = client.chat.completions.create(
            model="gemma3:270m",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": final_prompt}
            ],
        )

        ai_reply = response.choices[0].message.content

        # Step 4 — return both response + relevant products
        return {"response": ai_reply}

    except Exception as e:
        logger.error(f"Error communicating with Ollama: {e}")
        return {"response": "خطأ في الاتصال بنموذج "}
