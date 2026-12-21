"""Optional local LLM functions for Arabic MSA rewriting and summarization."""

import json
import logging
import os
import string
from typing import Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemma4:e2b"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_NUM_CTX = 2048

# Chunk by characters, not by segment count: Arabic tokenizes heavily, and a
# fixed number of segments can overflow num_ctx. Ollama silently drops the
# start of an over-long prompt, so keep chunks comfortably below the limit.
CHUNK_CHARS = 3000
MERGE_CHARS = 3000
MAX_MERGE_PASSES = 6

MSA_OPEN = "<فصحى>"
MSA_CLOSE = "</فصحى>"

MSA_RULES = (
    "أنت محرر لغوي. مهمتك تحويل نص منطوق بالعامية العربية إلى العربية الفصحى الحديثة.\n"
    "القواعد:\n"
    "1. احفظ المعنى والأسماء والأرقام كما هي.\n"
    "2. غيّر المفردات والتراكيب العامية فقط، ولا تعد صياغة الجمل الفصيحة.\n"
    "3. أبقِ الكلمات الإنجليزية والمصطلحات الأجنبية كما هي دون ترجمة.\n"
    "4. احذف حشو الكلام (مثل: يعني، اه، ايوه) إن لم يكن له معنى.\n"
    "5. إذا لم تفهم كلمة، أبقِها كما هي ولا تخمّن.\n"
    "6. لا تضف معلومات ولا شرحًا ولا مقدمة.\n"
    f"7. أخرج النص الفصيح فقط داخل الوسم {MSA_OPEN}{MSA_CLOSE}."
)

# (dialect text, MSA text) pairs. Keep them short: each one costs context.
DIALECT_EXAMPLES = {
    "egyptian": [
        ("أنا رايح الشغل بكرة الصبح", "أنا ذاهب إلى العمل غدًا صباحًا"),
        ("مش عارف هو جه ليه اصلا", "لا أعرف لماذا جاء أصلًا"),
    ],
    "gulf": [
        ("أبغى أروح السوق الحين، تبي تجي معي؟",
         "أريد أن أذهب إلى السوق الآن، هل تريد أن تأتي معي؟"),
        ("وايد تعبان اليوم وما قدرت أخلص الشغل",
         "أنا متعب جدًا اليوم ولم أستطع أن أنهي العمل"),
    ],
    "levantine": [
        ("هلق مش فاضي، بدي خلص الشغل وبعدين منحكي",
         "لست متفرغًا الآن، أريد أن أنهي العمل ثم نتحدث"),
        ("شو رأيك نروح عالبحر بكرا؟", "ما رأيك أن نذهب إلى البحر غدًا؟"),
    ],
    "maghrebi": [
        ("ما فهمتش شنو بغيتي تقول، واش ممكن تعاود ليا",
         "لم أفهم ماذا تريد أن تقول، هل يمكنك أن تعيد عليّ؟"),
        ("غادي نمشي للسوق دابا، بغيتي شي حاجة؟",
         "سأذهب إلى السوق الآن، هل تريد شيئًا؟"),
    ],
    "iraqi": [
        ("ما اكدر اجي باچر لان عندي شغلة مهمة",
         "لا أستطيع أن آتي غدًا لأن لدي أمرًا مهمًا"),
        ("هسه آني بالبيت، تعال إذا تريد", "أنا الآن في البيت، تعال إن أردت"),
    ],
}

# Always included: shows that English words stay untouched.
COMMON_EXAMPLES = [
    ("لازم نعمل meeting النهارده عشان نخلص الموضوع ده",
     "يجب أن نعقد meeting اليوم لننهي هذا الموضوع"),
]

DEFAULT_DIALECT = "mixed"


def build_msa_system(dialect: Optional[str] = None) -> str:
    """Build the MSA system prompt with few-shot examples for one dialect.

    dialect: egyptian | gulf | levantine | maghrebi | iraqi | mixed.
    "mixed" (the default) uses the first example of every dialect, which suits
    a corpus with several dialects. A specific dialect uses all of that
    dialect's examples, which is more accurate when the corpus is uniform.
    Falls back to the GEMMA_DIALECT environment variable.
    """
    dialect = (dialect or os.environ.get("GEMMA_DIALECT", DEFAULT_DIALECT)).lower()
    if dialect == "mixed":
        pairs = [examples[0] for examples in DIALECT_EXAMPLES.values()]
    elif dialect in DIALECT_EXAMPLES:
        pairs = list(DIALECT_EXAMPLES[dialect])
    else:
        valid = ", ".join([*DIALECT_EXAMPLES, "mixed"])
        raise ValueError(f"Unknown dialect {dialect!r}. Use one of: {valid}.")
    pairs += COMMON_EXAMPLES
    shots = "\n\n".join(
        f"مثال:\n<نص>{src}</نص>\n{MSA_OPEN}{msa}{MSA_CLOSE}" for src, msa in pairs
    )
    return f"{MSA_RULES}\n\n{shots}"


SUMMARY_SYSTEM = (
    "أنت مساعد يلخّص تفريغًا صوتيًا قد يحتوي على لهجة عامية وأخطاء تعرّف آلي.\n"
    "اكتب ملخصًا بالعربية الفصحى في ٣ إلى ٥ نقاط، كل نقطة تبدأ بـ «- » وتحمل فكرة واحدة.\n"
    "التزم بما ورد في النص فقط، ولا تستنتج، ولا تذكر أرقام المقاطع، "
    "وتجاهل الكلمات غير المفهومة.\n"
    "أخرج النقاط فقط دون مقدمة."
)

MERGE_SYSTEM = (
    "فيما يلي ملخصات جزئية لأجزاء متتالية من نفس التسجيل.\n"
    "ادمجها في ملخص واحد من ٣ إلى ٦ نقاط، كل نقطة تبدأ بـ «- »، وأزل التكرار، "
    "وحافظ على الترتيب الزمني، ولا تضف معلومات جديدة. أخرج النقاط فقط."
)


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


def _num_ctx() -> int:
    try:
        num_ctx = int(os.environ.get("GEMMA_OLLAMA_NUM_CTX", DEFAULT_NUM_CTX))
    except ValueError as exc:
        raise ValueError("GEMMA_OLLAMA_NUM_CTX must be a positive integer.") from exc
    if num_ctx < 512:
        raise ValueError("GEMMA_OLLAMA_NUM_CTX must be at least 512.")
    return num_ctx


def _generate(processor, model, prompt: str, max_new_tokens: int) -> str:
    num_ctx = _num_ctx()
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
                "repeat_penalty": 1.1,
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

    # Ollama truncates an over-long prompt silently (dropping the beginning),
    # so surface it instead of saving a result built from partial input.
    prompt_tokens = result.get("prompt_eval_count")
    if isinstance(prompt_tokens, int) and prompt_tokens >= num_ctx - 8:
        logger.warning(
            "Prompt used %d of %d context tokens; the input was probably truncated. "
            "Raise GEMMA_OLLAMA_NUM_CTX or use smaller chunks.",
            prompt_tokens,
            num_ctx,
        )
    if result.get("done_reason") == "length":
        logger.warning(
            "Output hit the %d-token limit and may be cut off.", max_new_tokens
        )
    return response


def _extract_tagged(response: str, open_tag: str, close_tag: str) -> str:
    """Return the text inside open_tag/close_tag, tolerating a missing tag."""
    if open_tag in response:
        response = response.split(open_tag, 1)[1]
    return response.split(close_tag, 1)[0].strip()


def rewrite_to_msa(processor, model, text: str, dialect: Optional[str] = None) -> str:
    """Rewrite dialectal Arabic transcript text into Modern Standard Arabic."""
    text = text.strip()
    if not text:
        return ""
    # The prompt ends with the open tag so the model continues straight into
    # the answer; the closing tag lets us cut off any trailing chatter.
    prompt = f"{build_msa_system(dialect)}\n\n<نص>{text}</نص>\n{MSA_OPEN}"
    max_new_tokens = min(1024, max(128, len(text) * 2))
    response = _generate(processor, model, prompt, max_new_tokens)
    return _extract_tagged(response, MSA_OPEN, MSA_CLOSE) or response.strip()


# ---------------------------------------------------------------------------
# Punctuation (ترقيم)
# ---------------------------------------------------------------------------
PUNCT_OPEN = "<مرقم>"
PUNCT_CLOSE = "</مرقم>"
PUNCT_CHUNK_CHARS = 1000  # keep prompt + chunk + output well inside num_ctx
PUNCT_MIN_SPLIT_WORDS = 16  # below this, a failed chunk is not split further

_PUNCT_TABLE = {
    ord(ch): " " for ch in set(string.punctuation) | set("،؛؟«»…—–“”‘’٪")
}

PUNCT_SYSTEM = (
    "أنت مدقق ترقيم. مهمتك إضافة علامات الترقيم فقط إلى نص منطوق مفرّغ آليًا "
    "ولا يحتوي على ترقيم.\n"
    "القواعد:\n"
    "1. لا تغيّر أي كلمة، ولا تحذف، ولا تضف، ولا تعد ترتيب الكلمات. "
    "لا تصحح الإملاء ولا تحوّل اللهجة إلى الفصحى.\n"
    "2. استخدم العلامات العربية: الفاصلة «،» وعلامة الاستفهام «؟» "
    "والفاصلة المنقوطة «؛» والنقطة «.» وعلامة التعجب «!».\n"
    "3. ضع علامة استفهام بعد كل سؤال، ونقطة في نهاية كل جملة تامة، "
    "وفاصلة بين الجمل المعطوفة والعبارات المتتابعة.\n"
    "4. أبقِ الكلمات الإنجليزية والأرقام كما هي.\n"
    "5. لا تضف تشكيلًا ولا أسطرًا جديدة ولا شرحًا.\n"
    f"6. أخرج النص المرقّم فقط داخل الوسم {PUNCT_OPEN}{PUNCT_CLOSE}.\n\n"
    "مثال:\n"
    "<نص>يا سلام على الأكل ده تعالى كل معانا انت جاي ولا لأ</نص>\n"
    f"{PUNCT_OPEN}يا سلام على الأكل ده! تعالى كل معانا. انت جاي ولا لأ؟{PUNCT_CLOSE}\n\n"
    "مثال:\n"
    "<نص>وش تبي تسوي بعد الدوام انا ابغى اروح السوق تبي تجي معي</نص>\n"
    f"{PUNCT_OPEN}وش تبي تسوي بعد الدوام؟ انا ابغى اروح السوق، تبي تجي معي؟{PUNCT_CLOSE}\n\n"
    "مثال:\n"
    "<نص>هلق مش فاضي بدي خلص الشغل وبعدين منحكي شو رأيك</نص>\n"
    f"{PUNCT_OPEN}هلق مش فاضي، بدي خلص الشغل وبعدين منحكي. شو رأيك؟{PUNCT_CLOSE}\n\n"
    "مثال:\n"
    "<نص>لازم نعمل meeting النهارده عشان نخلص الموضوع ده وبعدين نبعت الـ report</نص>\n"
    f"{PUNCT_OPEN}لازم نعمل meeting النهارده عشان نخلص الموضوع ده، وبعدين نبعت الـ report.{PUNCT_CLOSE}"
)


def _words_only(text: str) -> List[str]:
    """Words of `text` with all punctuation stripped (used for integrity checks)."""
    return text.translate(_PUNCT_TABLE).split()


def _chunk_words(text: str, limit: int) -> List[str]:
    """Split text into word-aligned chunks of at most `limit` characters."""
    chunks: List[str] = []
    current: List[str] = []
    size = 0
    for word in text.split():
        if current and size + len(word) + 1 > limit:
            chunks.append(" ".join(current))
            current, size = [], 0
        current.append(word)
        size += len(word) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def _punctuate_chunk(processor, model, text: str, strict: bool) -> str:
    prompt = f"{PUNCT_SYSTEM}\n\n<نص>{text}</نص>\n{PUNCT_OPEN}"
    response = _generate(
        processor, model, prompt, min(1024, max(128, len(text) * 2))
    )
    result = " ".join(_extract_tagged(response, PUNCT_OPEN, PUNCT_CLOSE).split())

    # Punctuation must never change the words. Compare word-for-word.
    if result and _words_only(result) == _words_only(text):
        return result

    # The model altered, dropped or added words. Smaller pieces are easier for
    # a small model, so split the chunk in half and try each half.
    words = text.split()
    if len(words) > PUNCT_MIN_SPLIT_WORDS:
        mid = len(words) // 2
        left = _punctuate_chunk(processor, model, " ".join(words[:mid]), strict)
        right = _punctuate_chunk(processor, model, " ".join(words[mid:]), strict)
        return f"{left} {right}"

    message = "Gemma changed the words while punctuating; "
    if strict:
        raise RuntimeError(message + "nothing was saved.")
    logger.warning(message + "keeping this piece unpunctuated: %r", text[:60])
    return text


def add_punctuation(processor, model, text: str, strict: bool = False) -> str:
    """Add Arabic punctuation (، ؛ ؟ . !) to a transcript without changing words.

    The output is checked word-for-word against the input. A piece that fails
    the check is split and retried; if it still fails it is returned
    unpunctuated (strict=False) or raises RuntimeError (strict=True).
    """
    text = " ".join(text.split())
    if not text:
        return ""
    return " ".join(
        _punctuate_chunk(processor, model, chunk, strict)
        for chunk in _chunk_words(text, PUNCT_CHUNK_CHARS)
    )


def punctuate_transcripts(
    transcripts: List[Dict[str, str]], processor, model, strict: bool = False
) -> List[Dict[str, str]]:
    """Return copies of the transcripts with a new `punctuated_text` field.

    The original `text` is left untouched so it stays the ground truth.
    """
    return [
        {**item, "punctuated_text": add_punctuation(processor, model, item["text"], strict)}
        for item in transcripts
    ]


def summarize_text(processor, model, text: str, max_new_tokens: int = 192) -> str:
    """Summarize a block of transcript text into short MSA bullet points."""
    prompt = f"{SUMMARY_SYSTEM}\n\nالنص:\n{text}\n\nالملخص:"
    return _generate(processor, model, prompt, max_new_tokens)


def merge_summaries(processor, model, summaries: List[str], max_new_tokens: int = 256) -> str:
    """Merge partial summaries of consecutive parts into one summary."""
    joined = "\n\n".join(
        f"الجزء {index}:\n{summary}" for index, summary in enumerate(summaries, start=1)
    )
    prompt = f"{MERGE_SYSTEM}\n\n{joined}\n\nالملخص النهائي:"
    return _generate(processor, model, prompt, max_new_tokens)


def _group_by_chars(items: List[str], limit: int, min_items: int = 1) -> List[List[str]]:
    """Group consecutive strings so each group stays under `limit` characters.

    A single oversized item still gets its own group. `min_items` guarantees
    progress when merging (each group must hold at least that many items).
    """
    groups: List[List[str]] = []
    current: List[str] = []
    size = 0
    for item in items:
        if current and size + len(item) > limit and len(current) >= min_items:
            groups.append(current)
            current, size = [], 0
        current.append(item)
        size += len(item)
    if current:
        groups.append(current)
    return groups


def summarize_transcripts(
    transcripts: List[Dict[str, str]], processor, model
) -> str:
    """Summarize selected transcripts in bounded-size chunks (map-reduce)."""
    texts = [
        str(item.get("text", "")).strip()
        for item in transcripts
        if str(item.get("text", "")).strip()
    ]
    if not texts:
        return ""

    # Map: segment IDs are left out so they can't leak into the summary.
    partial_summaries = [
        summarize_text(processor, model, "\n".join(group))
        for group in _group_by_chars(texts, CHUNK_CHARS)
    ]

    # Reduce: merge with a dedicated prompt until one summary remains.
    for _ in range(MAX_MERGE_PASSES):
        if len(partial_summaries) <= 1:
            break
        partial_summaries = [
            merge_summaries(processor, model, group)
            for group in _group_by_chars(partial_summaries, MERGE_CHARS, min_items=2)
        ]
    if len(partial_summaries) > 1:
        # Safety net: should not happen, but never return a partial result silently.
        logger.warning("Merge pass limit reached; joining remaining summaries.")
        return "\n".join(partial_summaries)
    return partial_summaries[0]


def summarize_reviewed_transcripts(
    transcripts: List[Dict[str, str]], processor, model
) -> str:
    """Backward-compatible wrapper for older reviewed-transcript callers."""
    return summarize_transcripts(transcripts, processor, model)