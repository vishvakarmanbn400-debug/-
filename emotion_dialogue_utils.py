from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_SYSTEM_PROMPT = (
    "你是一个中文情感化对话助手。你的回复要真诚、温柔、会共情，"
    "能识别用户的情绪并用自然口语回应。不要说教，不要过度鸡汤；"
    "在安全边界内给出具体、轻松、让人舒服的支持。"
)

DEFAULT_MODEL_NAME = "Qwen/Qwen3-4B"
DEFAULT_ADAPTER_DIR = "outputs/qwen3-4b-emotion-lora"
QWEN3_THINK_END_TOKEN_ID = 151668


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def resolve_dtype(dtype: str = "auto") -> torch.dtype | str:
    dtype = (dtype or "auto").lower()
    if dtype == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if torch.cuda.is_available():
            return torch.float16
        return torch.float32
    if dtype in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if dtype in {"fp16", "float16"}:
        return torch.float16
    if dtype in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {dtype}")


def get_main_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_tokenizer(model_name_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_chat_model(
    model_name_or_path: str,
    adapter_path: str | None = None,
    load_in_4bit: bool = False,
    torch_dtype: str = "auto",
    device_map: str | None = "auto",
):
    dtype = resolve_dtype(torch_dtype)
    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": device_map,
        "torch_dtype": dtype,
    }

    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if dtype == torch.bfloat16 else torch.float16
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    tokenizer = load_tokenizer(model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tokenizer


def normalize_messages(messages: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    for message in messages:
        role = str(message.get("role", "")).strip()
        content = str(message.get("content", "")).strip()
        if role in {"system", "user", "assistant"} and content:
            normalized.append({"role": role, "content": content})
    return normalized


def ensure_system_message(
    messages: list[dict[str, str]], system_prompt: str | None = DEFAULT_SYSTEM_PROMPT
) -> list[dict[str, str]]:
    if not system_prompt:
        return messages
    if messages and messages[0]["role"] == "system":
        return messages
    return [{"role": "system", "content": system_prompt}] + messages


@dataclass
class ChatResult:
    content: str
    thinking: str = ""
    raw_text: str = ""


def split_qwen3_thinking(tokenizer, output_ids: list[int]) -> ChatResult:
    try:
        end_index = len(output_ids) - output_ids[::-1].index(QWEN3_THINK_END_TOKEN_ID)
    except ValueError:
        end_index = 0

    if end_index:
        thinking = tokenizer.decode(
            output_ids[:end_index],
            skip_special_tokens=True,
        ).strip()
        content = tokenizer.decode(
            output_ids[end_index:],
            skip_special_tokens=True,
        ).strip()
        thinking = re.sub(r"^<think>\s*", "", thinking).strip()
        thinking = re.sub(r"\s*</think>$", "", thinking).strip()
        return ChatResult(content=content, thinking=thinking)

    raw_text = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    return ChatResult(content=cleaned, raw_text=raw_text)


@torch.inference_mode()
def generate_chat_reply(
    model,
    tokenizer,
    messages: list[dict[str, str]],
    *,
    enable_thinking: bool = False,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.8,
    top_k: int = 20,
    repetition_penalty: float = 1.05,
) -> ChatResult:
    messages = normalize_messages(messages)
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs = tokenizer([text], return_tensors="pt")
    device = get_main_device(model)
    inputs = {key: value.to(device) for key, value in inputs.items()}

    do_sample = temperature is not None and temperature > 0
    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generation_kwargs["temperature"] = temperature

    generated = model.generate(**inputs, **generation_kwargs)
    input_length = inputs["input_ids"].shape[-1]
    output_ids = generated[0][input_length:].tolist()
    result = split_qwen3_thinking(tokenizer, output_ids)
    if not result.raw_text:
        result.raw_text = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
    return result


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def default_adapter_path() -> str | None:
    path = Path(os.getenv("ADAPTER_PATH", DEFAULT_ADAPTER_DIR))
    return str(path) if path.exists() else None
