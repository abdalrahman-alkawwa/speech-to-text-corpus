"""Optional local LLM functions for Arabic MSA rewriting and summarization."""

import json
import os
from typing import Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_MODEL = "gemma4:e2b"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_NUM_CTX = 2048
CHUNK_SIZE = 8


def _ollama_url() -> str:
    return os.environ.get("GEMMA_OLLAMA_URL", DEFAULT_OLLAMA_URL).rstrip("/")


def _request_json(url: str, payload: Optional[dict] = None, timeout: int = 20) -> dict:
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {_ollama_url()}. Start the Ollama app and try again."
        ) from exc


def load_model(model_id: Optional[str] = None):
    """Check local Ollama and the configured quantized Gemma 4 model."""
    model_id = model_id or os.environ.get("GEMMA_OLLAMA_MODEL", DEFAULT_MODEL)
    tags = _request_json(f"{_ollama_url()}/api/tags")
    installed = {item.get("name") for item in tags.get("models", [])}
    if model_id not in installed:
        raise RuntimeError(
            f"Ollama is running, but {model_id!r} is not downloaded. "
            f"Run `ollama pull {model_id}` in PowerShell, then retry."
        )
    # Keep the established call shape; Ollama owns and quantizes the model.
    return None, model_id, model_id


def unload_model(model=None) -> None:
    """Ollama manages model memory and unloads it after its idle timeout."""
    return None


def _generate(processor, model, prompt: str, max_new_tokens: int) -> str:
    try:
        num_ctx = int(os.environ.get("GEMMA_OLLAMA_NUM_CTX", DEFAULT_NUM_CTX))
    except ValueError as exc:
        raise ValueError("GEMMA_OLLAMA_NUM_CTX must be a positive integer.") from exc
    if num_ctx < 512:
        raise ValueError("GEMMA_OLLAMA_NUM_CTX must be at least 512.")
    result = _request_json(
        f"{_ollama_url()}/api/generate",
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "keep_alive": "5m",
            "options": {
                "temperature": 0,
                "num_predict": max_new_tokens,
                "num_ctx": num_ctx,
                "num_batch": 128,
            },
        },
        timeout=600,
    )
    response = str(result.get("response") or "").strip()
    if not response:
        thinking_chars = len(str(result.get("thinking") or ""))
        detail = (
            f" Ollama produced {thinking_chars} characters of reasoning but no final text."
            if thinking_chars
            else " Ollama returned no text."
        )
        raise RuntimeError(
            "Gemma returned an empty result, so nothing was saved." + detail +
            " Update Ollama if the think=false option is unsupported, then retry."
        )
    return response


def rewrite_to_msa(processor, model, text: str) -> str:
    prompt = (
        "حوّل النص العربي المنطوق باللهجة إلى العربية الفصحى الحديثة مع الحفاظ "
        "على المعنى والأسماء والأرقام. صحّح الصياغة فقط؛ لا تضف معلومات ولا "
        "تشرح. إذا كان النص إنجليزيًا أو مختلطًا، فأبقِه كما هو مع ترجمة "
        "المعنى العربي فقط عند وضوحه. أعد النص المحوّل وحده.\n\n"
        f"النص: {text}"
    )
    return _generate(processor, model, prompt, 256)


def summarize_text(processor, model, text: str, max_new_tokens: int = 192) -> str:
    prompt = (
        "لخّص المقطع التالي بالعربية الفصحى الحديثة في نقاط موجزة. التزم "
        "بالمعلومات الواردة فقط، ولا تستنتج معلومات غير مذكورة.\n\n"
        f"النص: {text}"
    )
    return _generate(processor, model, prompt, max_new_tokens)


def summarize_transcripts(
    transcripts: List[Dict[str, str]], processor, model
) -> str:
    """Summarize selected transcripts in bounded-size chunks."""
    partial_summaries = []
    for start in range(0, len(transcripts), CHUNK_SIZE):
        chunk = transcripts[start:start + CHUNK_SIZE]
        text = "\n".join(
            f"{item['segment_id']}: {item['text']}" for item in chunk
        )
        partial_summaries.append(summarize_text(processor, model, text))
    while len(partial_summaries) > 1:
        partial_summaries = [
            summarize_text(processor, model, "\n".join(partial_summaries[start:start + 4]))
            for start in range(0, len(partial_summaries), 4)
        ]
    return partial_summaries[0] if partial_summaries else ""


def summarize_reviewed_transcripts(
    transcripts: List[Dict[str, str]], processor, model
) -> str:
    """Backward-compatible wrapper for older reviewed-transcript callers."""
    return summarize_transcripts(transcripts, processor, model)
