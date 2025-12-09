from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from pathlib import Path
from openai import OpenAI

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


app = FastAPI()
client = OpenAI(base_url="http://localhost:11434/v1", api_key="")  # No API key needed for local Ollama

# CORS – allow embedding and external calls if needed
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# FIX: Use absolute path for Hugging Face Spaces
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ChatRequest(BaseModel):
    message: str


@app.get("/", response_class=HTMLResponse)
def serve_html():
    index_path = STATIC_DIR / "index.html"
    return index_path.read_text(encoding="utf-8")

@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    user_message = req.message.strip()

    if not user_message:
        return {"response": "من فضلك اكتب رسالة للبدء."}

    try:
        response = client.chat.completions.create(
            model="gemma3:270m",
            messages=[
                {"role": "user", "content": user_message}
            ],
        )

        ai_reply = response.choices[0].message.content
        return {"response": ai_reply}

    except Exception as e:
        logger.error(f"Error communicating with Ollama: {e}")
        return {"response": "خطأ في الاتصال بنموذج "}

@app.post("/chat-stream")
def chat_stream(req: ChatRequest):

    def token_generator():
        stream = client.chat.completions.create(
            model="gemma3:270m",
            messages=[
                {"role": "user", "content": req.message}
            ],
            stream=True   # ✅ enable streaming
        )

        for chunk in stream:
            if chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                yield token

    return StreamingResponse(
        token_generator(),
        media_type="text/plain"
    )
