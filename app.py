from __future__ import annotations

import os
import time
import uuid
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from emotion_dialogue_utils import (
    DEFAULT_MODEL_NAME,
    DEFAULT_SYSTEM_PROMPT,
    default_adapter_path,
    ensure_system_message,
    generate_chat_reply,
    load_chat_model,
    str2bool,
)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    prompt: str | None = None
    messages: list[Message] | None = None
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    enable_thinking: bool = False
    max_new_tokens: int = Field(default=512, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.8, ge=0.0, le=1.0)
    top_k: int = Field(default=20, ge=0)
    repetition_penalty: float = Field(default=1.05, ge=0.1, le=3.0)


class ChatResponse(BaseModel):
    reply: str
    thinking: str = ""
    model: str
    adapter: str | None = None
    latency_ms: int


class OpenAIChatRequest(BaseModel):
    model: str | None = None
    messages: list[Message]
    stream: bool = False
    temperature: float = 0.7
    top_p: float = 0.8
    max_tokens: int | None = None
    max_new_tokens: int | None = None
    enable_thinking: bool = False


MODEL_PATH = os.getenv("MODEL_PATH", DEFAULT_MODEL_NAME)
if "ADAPTER_PATH" in os.environ:
    ADAPTER_PATH = os.getenv("ADAPTER_PATH") or None
else:
    ADAPTER_PATH = default_adapter_path()
LOAD_IN_4BIT = str2bool(os.getenv("LOAD_IN_4BIT", "false"))
TORCH_DTYPE = os.getenv("TORCH_DTYPE", "auto")
DEVICE_MAP = os.getenv("DEVICE_MAP", "auto")
ENABLE_THINKING = str2bool(os.getenv("ENABLE_THINKING", "false"))

app = FastAPI(title="Emotion Dialogue LLM", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
tokenizer = None


@app.on_event("startup")
def startup() -> None:
    global model, tokenizer
    model, tokenizer = load_chat_model(
        MODEL_PATH,
        adapter_path=ADAPTER_PATH,
        load_in_4bit=LOAD_IN_4BIT,
        torch_dtype=TORCH_DTYPE,
        device_map=DEVICE_MAP,
    )


@app.get("/health")
def health() -> dict[str, str | bool | None]:
    return {
        "ok": model is not None and tokenizer is not None,
        "model": MODEL_PATH,
        "adapter": ADAPTER_PATH,
        "load_in_4bit": LOAD_IN_4BIT,
    }


def request_messages(request: ChatRequest) -> list[dict[str, str]]:
    if request.messages:
        return ensure_system_message([message.model_dump() for message in request.messages], request.system_prompt)
    if request.prompt:
        return ensure_system_message([{"role": "user", "content": request.prompt}], request.system_prompt)
    raise HTTPException(status_code=400, detail="Provide either prompt or messages.")


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    started = time.perf_counter()
    result = generate_chat_reply(
        model,
        tokenizer,
        request_messages(request),
        enable_thinking=request.enable_thinking or ENABLE_THINKING,
        max_new_tokens=request.max_new_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        repetition_penalty=request.repetition_penalty,
    )
    latency_ms = int((time.perf_counter() - started) * 1000)
    return ChatResponse(
        reply=result.content,
        thinking=result.thinking,
        model=MODEL_PATH,
        adapter=ADAPTER_PATH,
        latency_ms=latency_ms,
    )


@app.post("/v1/chat/completions")
def openai_chat_completions(request: OpenAIChatRequest):
    if request.stream:
        raise HTTPException(status_code=400, detail="Streaming is not implemented in this lightweight server.")
    max_new_tokens = request.max_new_tokens or request.max_tokens or 512
    chat_request = ChatRequest(
        messages=request.messages,
        enable_thinking=request.enable_thinking,
        temperature=request.temperature,
        top_p=request.top_p,
        max_new_tokens=max_new_tokens,
    )
    response = chat(chat_request)
    created = int(time.time())
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": created,
        "model": request.model or MODEL_PATH,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": response.reply},
                "finish_reason": "stop",
            }
        ],
        "usage": None,
    }
