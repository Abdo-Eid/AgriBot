from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path

app = FastAPI()

# CORS – allow embedding and external calls if needed
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # you can restrict this later
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (we use it mainly for index.html now)
app.mount("/static", StaticFiles(directory="static"), name="static")


# ----------------- MODELS -----------------

class ChatRequest(BaseModel):
    message: str


# ----------------- ROUTES -----------------

@app.get("/", response_class=HTMLResponse)
def serve_html():
    """
    Serve the chat overlay HTML as the root page.
    """
    index_path = Path("static/index.html")
    return index_path.read_text(encoding="utf-8")


@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    """
    Chat endpoint.
    For now it returns a placeholder response.
    Later you will plug in your LLM here.
    """
    user_message = req.message.strip()

    # Placeholder logic – replace with real model call later
    if not user_message:
        reply = "Please type a message to start the conversation."
    else:
        reply = (
            "This is a placeholder response. "
            "The AI model will be integrated here later.\n\n"
            f"You said: \"{user_message}\""
        )

    return {"response": reply}
