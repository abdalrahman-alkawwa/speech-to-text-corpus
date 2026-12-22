
"""
Arabic Speech Corpus — Transcription Stage (Stage 7)

Engine A: faster-whisper large-v3-turbo
Engine B: Cohere Transcribe Arabic (local Hugging Face model)

Both engines process the same segment WAV files independently.

Engine B runs locally; no Cohere API key or internet connection
is needed after the model has been downloaded and cached.


Output:
    metadata/<video_id>_transcripts.json

The existing transcript records are preserved. Each engine updates
only its own fields, so running one engine does not overwrite the
other engine's results.
"""

import argparse
import gc
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
_DLL_HANDLES = []

if sys.platform == "win32":
    #site_packages contains the location where your virtual environment's installed Python packages live.
    site_packages = Path(sys.prefix) / "Lib" / "site-packages"

    cuda_dll_dirs = [
        site_packages / "nvidia" / "cublas" / "bin",
        site_packages / "nvidia" / "cudnn" / "bin",
        site_packages / "nvidia" / "cuda_runtime" / "bin",
    ]
# os.add_dll_directory() explicitly registers DLL search directories for Python's DLL-loading mechanism.
    for dll_dir in cuda_dll_dirs:
        if dll_dir.is_dir():
            _DLL_HANDLES.append(
                os.add_dll_directory(str(dll_dir))
            )

    # Also expose the DLL directories through PATH.
    # Updating PATH exposes those directories through the process environment for other components that may rely on PATH-based lookup.
    # They provide complementary ways of making the libraries discoverable.
    os.environ["PATH"] = (
        os.pathsep.join(str(p) for p in cuda_dll_dirs if p.is_dir())
        + os.pathsep
        + os.environ["PATH"]
    )
import time


from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def _load_project_environment() -> None:
    """Load project .env values without overriding existing process settings."""
    env_path = PROJECT_ROOT / ".env"
    try:
        from dotenv import load_dotenv
    except ImportError:
        # Keep .env support working in existing virtualenvs until the optional
        # requirements are refreshed. This fallback supports KEY=value and
        # quoted values, which is enough for the project's local config file.
        if env_path.is_file():
            for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[7:].lstrip()
                key, separator, value = line.partition("=")
                key = key.strip()
                if not separator or not key or key in os.environ:
                    continue
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                    value = value[1:-1]
                os.environ[key] = value
        return
    load_dotenv(env_path, override=False)


# Existing process environment variables take precedence over project .env.
_load_project_environment()

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SEGMENTS_DIR = PROJECT_ROOT / "data" / "segments"
METADATA_DIR = PROJECT_ROOT / "metadata"

DEFAULT_DOWNLOAD_ROOT = PROJECT_ROOT / ".cache" / "whisper"

EXPECTED_SAMPLE_RATE = 16000
SAVE_EVERY_N = 10            #determines how frequently transcription progress is saved.


# ============================================================
# 2. ENGINE A — FASTER-WHISPER
# ============================================================

WHISPER_MODEL = "large-v3-turbo"
WHISPER_ENGINE_TAG = "faster-whisper-large-v3-turbo"
WHISPER_LANGUAGE = "auto"
WHISPER_BEAM_SIZE = 5


# ============================================================
# 3. ENGINE B — COHERE TRANSCRIBE ARABIC (LOCAL)
# ============================================================

COHERE_MODEL = "CohereLabs/cohere-transcribe-arabic-07-2026"
COHERE_ENGINE_TAG = "cohere-transcribe-arabic-07-2026-local" 

COHERE_LANGUAGE = "ar"
SUPPORTED_COHERE_LANGUAGES = {"ar", "en"}
# The Cohere model card's offline quick start uses 256. 512 allowed pathological
# repetition loops to consume the entire generation budget on short clips.
COHERE_MAX_NEW_TOKENS = 256

# Gemma 4 audio input is supported by llama.cpp (not the Ollama Gemma package).
GEMMA_ENGINE_TAG = "gemma-4-E2B-it-qat-q4_0-gguf"
GEMMA_HF_MODEL = "google/gemma-4-E2B-it-qat-q4_0-gguf"
GEMMA_MAX_AUDIO_SECONDS = 30
GEMMA_CHUNK_TARGET_SECONDS = 28.0
GEMMA_FORCED_CUT_OVERLAP_SECONDS = 0.5

# Optional ASR comparison engines. Neither is called unless explicitly
# enabled by the pipeline and configured with credentials in the environment.
GEMINI_ASR_MODEL = os.getenv("GEMINI_ASR_MODEL", "gemini-3.5-transcribe").strip()
GEMINI_ENGINE_TAG = f"gemini-api-{GEMINI_ASR_MODEL}"
GEMINI_ASR_TIMEOUT_MS = 300_000
JAIS_ASR_ENGINE_TAG = "jais-asr-gguf-local"
JAIS_ASR_DEFAULT_URL = "http://127.0.0.1:8080"


# ============================================================
# 4. TRANSCRIPT FILE HELPERS
# ============================================================

def transcripts_path(video_id: str) -> Path:
    """Return the JSON file containing all transcripts for a video."""
    return METADATA_DIR / f"{video_id}_transcripts.json"


def gemini_setup_status() -> Tuple[bool, str]:
    """Return whether Gemini ASR is configured without exposing its key."""
    if not os.getenv("GEMINI_API_KEY"):
        return False, "Set GEMINI_API_KEY to enable Gemini transcription."
    try:
        installed = importlib.util.find_spec("google.genai") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        installed = False
    if not installed:
        return False, "Install requirements-cloud-asr.txt to enable Gemini."
    return True, f"Ready · {GEMINI_ASR_MODEL}"


def _new_gemini_client(api_key: str):
    """Create a Gemini client with bounded request time and no long retries."""
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            api_version="v1beta",
            timeout=GEMINI_ASR_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(
                attempts=3,
                initial_delay=3.0,
                max_delay=10.0,
                exp_base=2.0,
                jitter=0.2,
                http_status_codes=[500, 502, 503, 504],
            ),
        ),
    )


def jais_asr_setup_status() -> Tuple[bool, str]:
    """Check whether the local Jais-ASR llama.cpp server is reachable."""
    try:
        installed = importlib.util.find_spec("requests") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        installed = False
    if not installed:
        return False, "Install the optional comparison dependencies to enable Jais-ASR."
    base_url = os.getenv("JAIS_ASR_BASE_URL", JAIS_ASR_DEFAULT_URL).strip().rstrip("/")
    try:
        import requests
        response = requests.get(f"{base_url}/health", timeout=(0.5, 1.5))
        if not response.ok:
            return False, f"Jais-ASR server returned HTTP {response.status_code} at {base_url}."
    except Exception:
        return False, (
            f"Start the Jais-ASR llama.cpp server at {base_url} "
            "before enabling this local model."
        )
    return True, f"Ready · local Jais-ASR · {base_url} · Egyptian Arabic"


def validate_optional_asr_setup(run_gemini: bool = False, run_jais_asr: bool = False) -> None:
    """Fail before pipeline work if a selected optional API is not ready."""
    errors = []
    if run_gemini:
        ready, message = gemini_setup_status()
        if not ready:
            errors.append(f"Gemini: {message}")
    if run_jais_asr:
        ready, message = jais_asr_setup_status()
        if not ready:
            errors.append(f"Jais-ASR: {message}")
    if errors:
        raise RuntimeError("\n".join(errors))


def load_records(path: Path) -> List[Dict[str, Any]]:
    """Load transcript records, returning an empty list if absent."""
    if not path.exists():
        raise FileNotFoundError(f"Transcript metadata not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        records = json.load(f)

    if not isinstance(records, list):
        raise ValueError(
            f"Expected a JSON list in {path}, got {type(records).__name__}"
        )

    return records


def save_records(path: Path, records: List[Dict[str, Any]]) -> None:
    """
    Save transcript records safely.

    A temporary file is written first. os.replace() then replaces the
    original file, reducing the risk of losing metadata if interrupted.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as f:
        #converts the Python records into JSON and writes them to the temporary file.
        #ensure_ascii=False: preserves Arabic characters rather than converting them into escaped Unicode sequences.
        #indent=2: formats the JSON with two spaces of indentation, making it easier for humans to read.
        json.dump(records, f, ensure_ascii=False, indent=2)

    os.replace(temporary_path, path)


# ============================================================
# 5. FIND THE WAV FILE ASSOCIATED WITH A SEGMENT
# ============================================================

def find_segment_audio(
    video_id: str,
    record: Dict[str, Any],
) -> Path:
    """
    Locate a segment WAV file.

    First, try any audio path already stored in the record.
    Then try the common segment directory layouts.
    Finally, search under data/segments for the segment ID.
    """

    segment_id = str(record.get("segment_id", "")).strip()

    if not segment_id:
        raise ValueError("A transcript record is missing segment_id.")

    # Try paths stored in the metadata record.
    possible_path_fields = (
        "wav_path",
        "audio_path",
        "audio_file",
        "segment_path",
        "file_path",
    )

    for field in possible_path_fields:
        stored_path = record.get(field)

        if not stored_path:
            continue

        candidate = Path(str(stored_path))

        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate

        if candidate.is_file():
            return candidate

    # Try common directory layouts.
    candidates = [
        SEGMENTS_DIR / video_id / f"{segment_id}.wav",
        SEGMENTS_DIR / f"{video_id}_{segment_id}.wav",
        SEGMENTS_DIR / f"{segment_id}.wav",
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    # Fallback: search for a WAV whose filename matches the segment ID.
    if SEGMENTS_DIR.exists():
        matches = list(SEGMENTS_DIR.rglob(f"{segment_id}.wav"))

        if matches:
            # Prefer a match inside a directory named after this video.
            for match in matches:
                if video_id in str(match):
                    return match

            return matches[0]

    raise FileNotFoundError(
        f"Could not find WAV for segment '{segment_id}' "
        f"belonging to video '{video_id}'."
    )


# ============================================================
# 6. MODEL MEMORY CLEANUP
# ============================================================

def unload_model() -> None:
    """
    Release unused Python objects and GPU memory.

    This is particularly important because Engine A and Engine B
    should not occupy GPU memory at the same time.
    """
    gc.collect()

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    except Exception:
        pass


# ============================================================
# 7. LOAD ENGINE A — FASTER-WHISPER
# ============================================================

def load_whisper():
    """Load faster-whisper, with Windows DLL setup when necessary."""

    if os.name == "nt":
        try:
            import torch

            torch_lib = Path(torch.__file__).resolve().parent / "lib"

            if torch_lib.is_dir() and hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(torch_lib))

        except Exception:
            pass

    from faster_whisper import WhisperModel

    print(f"\nLoading Engine A: {WHISPER_MODEL}")

    model = WhisperModel(
        WHISPER_MODEL,          #Which pretrained model to load.
        device="cuda",          #Tells faster-whisper to use the NVIDIA GPU through CUDA.
        compute_type="float16", #determines the numerical precision used for model computations.
        download_root=str(DEFAULT_DOWNLOAD_ROOT), #Tells faster-whisper where to store downloaded model files.
    )

    print("Engine A loaded.")

    return model


# ============================================================
# 8. ENGINE A — TRANSCRIBE ONE SEGMENT
# ============================================================

def transcribe_whisper(
    model,               #pass that loaded model into this function
    wav_path: Path,      #location of the audio file we want Whisper to transcribe.
    language: str = "auto",
) -> Dict[str, Any]:
    """
    Transcribe one WAV file using faster-whisper.

    The returned metadata includes the same diagnostic fields
    used by the evaluator.
    """

    segments, info = model.transcribe(
        str(wav_path),                                     #tells Whisper which audio file to process
        language=None if language == "auto" else language,
        beam_size=WHISPER_BEAM_SIZE,
        vad_filter=False,
        condition_on_previous_text=False,
        word_timestamps=True,
    )

    text_parts = []         #creates an empty Python list ,  to collect the text from each segment that Whisper produces.
                           

    weighted_logprob_sum = 0.0  #numeric accumulator , gradually collect a total based on each segment's average log probability and duration
    total_duration = 0.0       #track the combined duration of the Whisper segments that have valid average log probabilities

    no_speech_values = []     #An empty list for collecting each segment's no_speech_prob value.
    compression_values = []   #An empty list for collecting each segment's compression_ratio value.
    word_timestamps = []

    for segment in segments:
        text_parts.append(segment.text.strip())

        for word in getattr(segment, "words", None) or []:
            if word.start is None or word.end is None:
                continue
            word_timestamps.append({
                "text": str(word.word or ""),
                "start_sec": float(word.start),
                "end_sec": float(word.end),
            })

        duration = max(
            0.0,
            float(segment.end) - float(segment.start),
        )

        if segment.avg_logprob is not None and duration > 0:
            weighted_logprob_sum += (
                float(segment.avg_logprob) * duration
            )
            total_duration += duration

        if segment.no_speech_prob is not None:
            #estimate of how likely the segment is to contain no speech.
            no_speech_values.append(float(segment.no_speech_prob))  

        if segment.compression_ratio is not None:
            #how compressible the generated text is. It can help identify unusual repetitive output.
            compression_values.append(float(segment.compression_ratio))

    transcript = " ".join(part for part in text_parts if part).strip()

    average_logprob = (
        weighted_logprob_sum / total_duration
        if total_duration > 0
        else None
    )

    return {
        "asr_a_engine": WHISPER_ENGINE_TAG,
        "asr_a_text": transcript,
        "asr_a_language": getattr(info, "language", None),
        "asr_a_language_mode": language,
        "asr_a_language_probability": getattr(
            info, "language_probability", None
        ),
        "asr_a_avg_logprob": average_logprob,
        "asr_a_no_speech_prob": (
            max(no_speech_values) if no_speech_values else None
        ),
        "asr_a_compression_ratio": (
            max(compression_values) if compression_values else None
        ),
        "whisper_word_timestamps": word_timestamps,
    }


def get_word_timestamps_for_regions(
    model,
    wav_path: Path,
    regions: List[Dict[str, Any]],
    language: str = "auto",
) -> List[List[Dict[str, Any]]]:
    """Return absolute Whisper word timings for speech/mixed regions.

    The returned list aligns by index with ``regions``. A region whose
    transcription or timing extraction fails receives an empty word list so
    segmentation can fall back to pause detection and manual review.
    """
    audio, sample_rate = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sample_rate != EXPECTED_SAMPLE_RATE:
        raise ValueError(
            f"Word timestamp extraction expects {EXPECTED_SAMPLE_RATE} Hz audio; "
            f"received {sample_rate} Hz."
        )

    words_by_region: List[List[Dict[str, Any]]] = [[] for _ in regions]
    model_language = None if language == "auto" else language

    for region_idx, region in enumerate(regions):
        if region.get("label") not in ("speech", "mixed"):
            continue
 #max to prevent negative start times, which could occur due to misalignment or errors in the segmentation process.
        region_start = max(0.0, float(region["start_sec"]))
#min to ensure the end time does not exceed the total duration of the audio file, 
# which could happen if the segmentation process overestimates the region's length or if there are discrepancies in the audio file's metadata.
        region_end = min(len(audio) / sample_rate, float(region["end_sec"])) 

        #convert the region's time boundaries into sample positions so we can extract the corresponding audio.
        #converts the calculated sample positions into whole-number indices.
        start_sample = int(region_start * sample_rate)
        end_sample = int(region_end * sample_rate)

        if end_sample <= start_sample:
            continue

        try:
            segments, _ = model.transcribe(
                audio[start_sample:end_sample], #extracts only the samples between those two positions.
                language=model_language,
                beam_size=WHISPER_BEAM_SIZE,
                vad_filter=False,
                condition_on_previous_text=False,
                word_timestamps=True,
            )
            #create an empty list that will hold all the word timestamps extracted from the current region.
            region_words: List[Dict[str, Any]] = []
            #Outter loop 
            #Divide the audio region into multiple internal transcription segments. This loop visits each one.
            for segment in segments:
                #Inner loop
                #For each segment, we visit its individual words.
                #if word.start contains a list of words, we iterate over that list.
                #if word.start is None or empty, we iterate over an empty list instead.
                for word in segment.words or []:
                    #if either boundary is missing.We cannot create a reliable timestamp entry 
                    if word.start is None or word.end is None:
                        continue
                    #build the word dictionary
                    region_words.append({
                        "start_sec": region_start + float(word.start),   #Convert a relative timestamp into an absolute timestamp.
                        "end_sec": region_start + float(word.end),
                        "text": word.word,                               #Retrieves the actual word recognized by Whisper
                        "probability": float(word.probability),          #Retrieves Whisper's probability score for that word and converts it to a floating-point number.
                    })
            words_by_region[region_idx] = region_words                   #Replace the empty list for this region with the actual word timestamps we just collected.
            print(
                f"[Whisper alignment] Region {region_idx + 1}: "
                f"{len(region_words)} word timestamps"
            )
        except Exception as exc:
            print(
                f"[Whisper alignment] Region {region_idx + 1} failed; "
                f"using pause-only segmentation: {exc}"
            )

    return words_by_region


# ============================================================
# 9. LOAD ENGINE B — LOCAL COHERE TRANSCRIBE ARABIC
# ============================================================

def load_cohere():
    """
    Load the official Cohere Transcribe Arabic model locally.

    On an NVIDIA GPU, use FP16 to reduce memory consumption.
    If CUDA is unavailable, fall back to CPU inference.
    """

    import torch

    try:
        from transformers import (
            AutoProcessor,                      #loads the processor associated with the Cohere model.
            CohereAsrForConditionalGeneration, #loads the actual Cohere speech recognition model.
        )
    except ImportError as exc:
        raise ImportError(
            "Your Transformers installation does not include "
            "CohereAsrForConditionalGeneration.\n"
            "Install Transformers 5.4.0 or newer."
        ) from exc

    if torch.cuda.is_available():
        device = "cuda"
        model_dtype = torch.float16

        print("\nCUDA detected.")
        print(f"GPU: {torch.cuda.get_device_name(0)}")

        #free_memory: currently available GPU memory, in bytes.
        #total_memory: total GPU memory, in bytes.
        free_memory, total_memory = torch.cuda.mem_get_info()

        print(
            "GPU memory: "  #in GB, calculated by dividing the byte values by 1024^3 (1 GiB = 1024^3 bytes).
            f"{free_memory / (1024 ** 3):.2f} GB free / "
            f"{total_memory / (1024 ** 3):.2f} GB total"
        )

    else:
        device = "cpu"
        model_dtype = torch.float32

        print("\nCUDA not detected. Cohere will run on CPU.")
        print("CPU inference will be considerably slower.")

    print(f"\nLoading Engine B: {COHERE_MODEL}")
    print("The model will be downloaded the first time it is used.")

    processor = AutoProcessor.from_pretrained(COHERE_MODEL)

    model = CohereAsrForConditionalGeneration.from_pretrained(
        COHERE_MODEL,
        torch_dtype=model_dtype,
        device_map="auto" if device == "cuda" else None,
    )

    if device == "cpu":
        model = model.to("cpu")

    model.eval()

    print("Engine B loaded.")

    return processor, model


# ============================================================
# 10. ENGINE B — TRANSCRIBE ONE SEGMENT
# ============================================================

def transcribe_cohere(
    processor,                #Prepares the audio in the format Cohere expects
    model,                    #	The already-loaded Cohere ASR model
    wav_path: Path,           #	Path to the WAV file we're transcribing
    language: str = COHERE_LANGUAGE,    #Language passed to Cohere; defaults to COHERE_LANGUAGE
    language_mode: Optional[str] = None,  #Records the language mode requested by the user or pipeline
) -> Dict[str, Any]:
    """
    Transcribe one WAV file using local Cohere Transcribe Arabic.

    The corpus segmenter is expected to produce 16 kHz WAV files.
    Cohere's processor receives the waveform and language setting.
    """

    import torch

    audio, sample_rate = sf.read(
        str(wav_path),
        dtype="float32",
    )

    # Convert stereo audio to mono if necessary.
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    if audio.ndim != 1:
        raise ValueError(
            f"Expected mono audio after conversion: {wav_path}"
        )

    if sample_rate != EXPECTED_SAMPLE_RATE:
        raise ValueError(
            f"Expected {EXPECTED_SAMPLE_RATE} Hz audio, "
            f"but found {sample_rate} Hz in {wav_path}."
        )

    # Convert to the format expected by the Cohere processor.
    inputs = processor(
        audio,
        sampling_rate=EXPECTED_SAMPLE_RATE,
        return_tensors="pt", #This tells the processor to return its results as PyTorch tensors.
        language=language,
    )

    # Move input tensors to the same device as the model and converts their data type to match the model..
    inputs.to(
        model.device,             
        dtype=model.dtype,
    )

    with torch.inference_mode(): #inference_mode() tells PyTorch that we're only using the model to make predictions.
        outputs = model.generate(
            **inputs,            #unpacking 
            max_new_tokens=COHERE_MAX_NEW_TOKENS,
        )

    generated_tokens, hit_token_limit = _generation_diagnostics(
        outputs=outputs,    
        inputs=inputs,
        model=model,
        max_new_tokens=COHERE_MAX_NEW_TOKENS,
    )

    # Decode the generated tokens into text.
    decoded = processor.decode(
        outputs,                #contains the tokens generated by Cohere.
        skip_special_tokens=True,
    )

    # Some processor versions return a list; others return a string.
    if isinstance(decoded, (list, tuple)):
        transcript = decoded[0] if decoded else ""
    else:
        transcript = decoded

    transcript = str(transcript).strip()

    quality_flags = _transcript_quality_flags(transcript)
    if hit_token_limit:
        quality_flags.insert(0, "token_limit_reached")

    return {
        "asr_b_engine": COHERE_ENGINE_TAG,
        "asr_b_text": transcript,
        "asr_b_confidence": None,
        "asr_b_language": language,
        "asr_b_language_mode": language_mode or language,
        "asr_b_status": "transcribed",
        "asr_b_generated_tokens": generated_tokens,
        "asr_b_hit_token_limit": hit_token_limit,
        "asr_b_quality_flags": quality_flags,
    }


def _plan_gemma_chunks(
    audio: np.ndarray,
    sr: int,
    max_chunk_sec: float = GEMMA_CHUNK_TARGET_SECONDS,
    word_timestamps: Optional[List[Dict[str, Any]]] = None,
) -> List[Tuple[float, float, bool]]:
    """Split audio >30s into <=max_chunk_sec windows at pauses/word gaps.

    Returns a list of ``(start_sec, end_sec, used_overlap)`` tuples. Clean
    pause cuts use zero overlap so no words are duplicated for voting; forced
    energy-valley cuts add a small overlap so boundary words are not clipped.
    """
    from src.segmenter import find_cut_point_details

    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    duration = len(mono) / float(sr)
    if duration <= GEMMA_MAX_AUDIO_SECONDS:
        return [(0.0, duration, False)]

    chunks: List[Tuple[float, float, bool]] = []
    current_sec = 0.0
    prev_forced = False
    while current_sec < duration - 1e-3:
        remaining = duration - current_sec
        if remaining <= max_chunk_sec:
            chunks.append((current_sec, duration, prev_forced))
            break

        # Balance the split when 1 cut suffices so we don't leave a tiny tail.
        if remaining <= 2.0 * max_chunk_sec:
            ideal = remaining / 2.0
            min_dur = max(5.0, min(ideal - 4.0, max_chunk_sec - 5.0))
        else:
            min_dur = 10.0

        details = find_cut_point_details(
            mono,
            sr,
            region_start_sec=0.0,
            current_cut_sec=current_sec,
            region_end_sec=duration,
            min_segment_duration_sec=min_dur,
            max_segment_duration_sec=max_chunk_sec,
            strict_word_boundaries=False,
            word_timestamps=word_timestamps,
        )
        cut_sec = float(details["cut_sec"])
        if cut_sec <= current_sec + 1.0 or cut_sec - current_sec > max_chunk_sec:
            cut_sec = min(duration, current_sec + max_chunk_sec)
            status = "forced_midpoint"
        else:
            status = str(details.get("status") or "pause")

        is_forced = status.startswith("forced_")
        end_sec = min(
            duration,
            cut_sec + (GEMMA_FORCED_CUT_OVERLAP_SECONDS if is_forced else 0.0),
        )
        if end_sec - current_sec > GEMMA_MAX_AUDIO_SECONDS:
            end_sec = min(duration, current_sec + GEMMA_MAX_AUDIO_SECONDS - 0.1)

        chunks.append((current_sec, end_sec, prev_forced))
        current_sec = cut_sec
        prev_forced = is_forced

    return chunks


def _dedupe_boundary_overlap(
    accumulated_tokens: List[str],
    next_tokens: List[str],
    language: str = "ar",
    max_overlap: int = 4,
) -> List[str]:
    """Drop duplicated leading words when adjacent chunks overlapped."""
    if not accumulated_tokens or not next_tokens:
        return next_tokens
    from src.normalizer import normalize_with_flags

    norm_lang = "ar" if language == "auto" else language
    tail_norm = [
        normalize_with_flags(tok, language=norm_lang)[0]
        for tok in accumulated_tokens[-max_overlap:]
    ]
    head_norm = [
        normalize_with_flags(tok, language=norm_lang)[0]
        for tok in next_tokens[:max_overlap]
    ]
    limit = min(len(tail_norm), len(head_norm))
    for k in range(limit, 0, -1):
        if tail_norm[-k:] == head_norm[:k] and all(tail_norm[-k:]):
            return next_tokens[k:]
    return next_tokens


def _transcribe_gemma4_single_clip(wav_path: Path, language: str = "ar") -> str:
    """Invoke llama.cpp CLI on a single <=30s audio clip and return text."""
    configured_cli = os.environ.get("LLAMA_CLI_PATH", "").strip()
    cli = configured_cli or shutil.which("llama-cli")

    language_name = {"ar": "Arabic", "en": "English"}.get(language)
    prompt = (
        f"Transcribe the following speech segment in {language_name} into "
        f"{language_name} text. "
        if language_name else
        "Transcribe the following speech segment in its original language. "
    ) + "Only output the transcription, with no newlines. When transcribing numbers, write digits."
    executable_args = [cli] if cli else []
    if not cli:
        llama = shutil.which("llama")
        if llama:
            executable_args = [llama, "cli"]
    if not executable_args:
        raise RuntimeError(
            "Gemma audio transcription needs llama.cpp installed. Add llama-cli.exe "
            "to PATH or set LLAMA_CLI_PATH to its full path. Ollama's Gemma model "
            "does not accept audio input."
        )
    command = executable_args + [
        "-hf", os.environ.get("GEMMA4_GGUF_MODEL", GEMMA_HF_MODEL),
        "--audio", str(wav_path.resolve()), "-p", prompt,
        "-n", "256", "-c", "8192", "-rea", "off", "--single-turn",
        "--simple-io", "--no-display-prompt", "--no-show-timings", "--log-disable",
    ]
    try:
        completed = subprocess.run(
            command, capture_output=True, timeout=600, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            "Gemma 4 audio transcription exceeded 10 minutes. The process was stopped; "
            "check that llama.cpp can use your GPU or try a shorter segment."
        ) from exc
    if completed.returncode:
        detail_bytes = completed.stderr or completed.stdout or b"no diagnostic output"
        detail = detail_bytes.decode("utf-8-sig", errors="replace").strip()
        raise RuntimeError(f"llama.cpp Gemma transcription failed: {detail[-1800:]}")
    output = (completed.stdout or b"").decode("utf-8-sig", errors="replace")
    # Some llama.cpp builds still echo the user prompt despite --no-display-prompt.
    # Keep only the generated response, then discard CLI timing/exit decorations.
    if prompt in output:
        output = output.rsplit(prompt, 1)[-1]
    elif "Loaded media from " in output:
        output = output.rsplit("Loaded media from ", 1)[-1]
        lines = output.splitlines()
        for line_index, line in enumerate(lines):
            if line.lstrip().startswith(">"):
                output = "\n".join(lines[line_index + 1:])
                break
    for decoration in ("[ Prompt:", "Exiting..."):
        if decoration in output:
            output = output.split(decoration, 1)[0]
    transcript = " ".join(output.split()).strip()
    if not transcript:
        raise RuntimeError("Gemma 4 returned an empty transcript.")
    return transcript


def transcribe_gemma4(
    wav_path: Path,
    language: str = "ar",
    word_timestamps: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Transcribe an audio clip with Gemma 4, chunking >30s audio at pauses."""
    wav_path = Path(wav_path)
    if not wav_path.is_file():
        raise FileNotFoundError(f"Gemma audio file not found: {wav_path}")
    info = sf.info(str(wav_path))
    duration = float(info.duration)
    if duration <= GEMMA_MAX_AUDIO_SECONDS:
        transcript = _transcribe_gemma4_single_clip(wav_path, language=language)
        return {
            "asr_c_engine": GEMMA_ENGINE_TAG,
            "asr_c_text": transcript,
            "asr_c_language": "ar" if language == "auto" else language,
        }

    import tempfile

    audio, sr = sf.read(str(wav_path), dtype="float32")
    chunks = _plan_gemma_chunks(audio, sr, word_timestamps=word_timestamps)
    merged_tokens: List[str] = []
    with tempfile.TemporaryDirectory(prefix="gemma_chunks_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for idx, (start_sec, end_sec, used_overlap) in enumerate(chunks):
            start_sample = max(0, int(round(start_sec * sr)))
            end_sample = min(len(audio), int(round(end_sec * sr)))
            chunk_wav = tmp_path / f"chunk_{idx:03d}.wav"
            sf.write(str(chunk_wav), audio[start_sample:end_sample], sr)
            chunk_text = _transcribe_gemma4_single_clip(chunk_wav, language=language)
            chunk_tokens = chunk_text.split()
            if used_overlap:
                chunk_tokens = _dedupe_boundary_overlap(
                    merged_tokens, chunk_tokens, language=language
                )
            merged_tokens.extend(chunk_tokens)

    transcript = " ".join(merged_tokens).strip()
    if not transcript:
        raise RuntimeError("Gemma 4 returned an empty transcript.")
    return {
        "asr_c_engine": GEMMA_ENGINE_TAG,
        "asr_c_text": transcript,
        "asr_c_language": "ar" if language == "auto" else language,
        "asr_c_chunked": True,
        "asr_c_chunk_count": len(chunks),
    }


def transcribe_video_c(
    video_id: str,
    limit: Optional[int] = None,
    force: bool = False,
    language: str = "auto",
) -> None:
    """Run optional Gemma 4 audio ASR for a video's segment records."""
    path = transcripts_path(video_id)
    records = load_records(path)
    processed = 0
    for record in records:
        if limit is not None and processed >= limit:
            break
        if not force and record.get("asr_c_text"):
            continue
        sid = record.get("segment_id", "unknown")
        print(f"\n[Engine C · Gemma 4] {sid}")
        result = transcribe_gemma4(
            find_segment_audio(video_id, record),
            language,
            word_timestamps=record.get("whisper_word_timestamps"),
        )
        record.update(result)
        processed += 1
        save_records(path, records)
        print(f"Transcript: {result['asr_c_text']}")
    print(f"\nGemma 4 finished for {video_id}. Processed: {processed}")


def transcribe_gemini_api(
    wav_path: Path,
    client=None,
    language: str = "auto",
) -> Dict[str, Any]:
    """Transcribe a segment with Gemini while preserving its spoken dialect."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY before running Gemini ASR.")
    if client is None:
        try:
            client = _new_gemini_client(api_key)
        except ImportError as exc:
            raise RuntimeError(
                "Gemini ASR needs the optional google-genai dependency. "
                "Install requirements-cloud-asr.txt."
            ) from exc

    wav_path = Path(wav_path)
    if not wav_path.is_file():
        raise FileNotFoundError(f"Gemini audio file not found: {wav_path}")
    uploaded_audio = None
    try:
        uploaded_audio = client.files.upload(file=wav_path)
        transcription_config = {"mode": {"type": "verbatim"}}
        if language == "ar":
            transcription_config["language_codes"] = ["ar-EG"]
        elif language == "en":
            transcription_config["language_codes"] = ["en-US"]
        response = client.interactions.create(
            model=GEMINI_ASR_MODEL,
            input=[
                {
                    "type": "audio",
                    "uri": uploaded_audio.uri,
                    "mime_type": uploaded_audio.mime_type or "audio/wav",
                }
            ],
            generation_config={
                "transcription_config": transcription_config,
            },
            timeout=GEMINI_ASR_TIMEOUT_MS / 1000,
        )
        transcript = " ".join((response.output_text or "").split()).strip()
    finally:
        if uploaded_audio is not None and getattr(uploaded_audio, "name", None):
            try:
                client.files.delete(name=uploaded_audio.name)
            except Exception as cleanup_error:
                print(f"[Gemini] Could not delete temporary uploaded audio: {cleanup_error}")
    if not transcript:
        raise RuntimeError("Gemini returned an empty transcript.")
    return {
        "asr_d_engine": GEMINI_ENGINE_TAG,
        "asr_d_text": transcript,
        "asr_d_language": language if language != "auto" else "",
        "asr_d_status": "transcribed",
    }


def transcribe_jais_asr_api(wav_path: Path, language: str = "EG") -> Dict[str, Any]:
    """Transcribe one segment using the local Jais-ASR OpenAI-compatible API."""
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError(
            "Jais-ASR's local API client needs requests. "
            "Install requirements-cloud-asr.txt."
        ) from exc
    wav_path = Path(wav_path)
    if not wav_path.is_file():
        raise FileNotFoundError(f"Jais-ASR audio file not found: {wav_path}")
    base_url = os.getenv("JAIS_ASR_BASE_URL", JAIS_ASR_DEFAULT_URL).strip().rstrip("/")
    language_code = "EG" if language in ("auto", "ar", "ar-EG", "EG") else language
    with wav_path.open("rb") as audio_file:
        response = requests.post(
            f"{base_url}/v1/audio/transcriptions",
            files={"file": (wav_path.name, audio_file, "audio/wav")},
            data={"language": language_code},
            timeout=(10, 300),
        )
    if not response.ok:
        raise RuntimeError(
            f"Jais-ASR server returned HTTP {response.status_code}: {response.text[:1200]}"
        )
    try:
        payload = response.json()
        transcript = str(payload.get("text", "")).strip()
        detected_language = str(payload.get("language") or language_code)
    except ValueError:
        transcript = response.text.strip()
        detected_language = language_code
    transcript = " ".join(transcript.split())
    # Jais sometimes prefixes its recognized text with the selected dialect
    # code. That marker is metadata, not spoken content, so omit it from saved
    # transcripts and downstream WER comparisons.
    transcript = re.sub(r"^\[EG\]\s*", "", transcript, count=1, flags=re.IGNORECASE)
    if not transcript:
        raise RuntimeError("Jais-ASR returned an empty transcript.")
    return {
        "asr_f_engine": JAIS_ASR_ENGINE_TAG,
        "asr_f_text": transcript,
        "asr_f_language": detected_language,
        "asr_f_status": "transcribed",
    }


def _transcribe_video_optional(
    video_id: str,
    engine_letter: str,
    engine_label: str,
    transcribe_one,
    limit: Optional[int] = None,
    force: bool = False,
    continue_on_error: bool = False,
) -> None:
    """Run an optional ASR engine on the same saved segment WAVs."""
    path = transcripts_path(video_id)
    records = load_records(path)
    text_field = f"asr_{engine_letter}_text"
    processed = skipped = failed = 0
    for record in records:
        if limit is not None and processed >= limit:
            break
        if not force and record.get(text_field):
            skipped += 1
            continue
        sid = record.get("segment_id", "unknown")
        print(f"\n[{engine_label}] {sid}")
        try:
            result = transcribe_one(find_segment_audio(video_id, record))
        except Exception as exc:
            if not continue_on_error:
                raise
            failed += 1
            record[f"asr_{engine_letter}_status"] = "failed"
            record[f"asr_{engine_letter}_error"] = str(exc)[:1200]
            save_records(path, records)
            print(
                f"[{engine_label}] {sid} failed after retries; "
                f"continuing to the next segment: {exc}"
            )
            continue
        record.update(result)
        record.pop(f"asr_{engine_letter}_error", None)
        processed += 1
        # Save each response immediately so an API timeout or quota error never
        # discards completed comparison transcripts.
        save_records(path, records)
        print(f"Transcript: {result[text_field]}")
    print(
        f"\n{engine_label} finished for {video_id}. "
        f"Processed: {processed}, skipped: {skipped}, failed: {failed}"
    )


def transcribe_video_gemini(
    video_id: str,
    limit: Optional[int] = None,
    force: bool = False,
    language: str = "auto",
) -> None:
    """Run optional Gemini audio ASR over the segment manifest."""
    validate_optional_asr_setup(run_gemini=True)
    client = _new_gemini_client(os.environ["GEMINI_API_KEY"].strip())
    try:
        _transcribe_video_optional(
            video_id, "d", "Engine D · Gemini",
            lambda path: transcribe_gemini_api(
                path, client=client, language=language
            ),
            limit=limit, force=force,
            continue_on_error=True,
        )
    finally:
        close_client = getattr(client, "close", None)
        if callable(close_client):
            close_client()


def transcribe_video_jais_asr(
    video_id: str,
    limit: Optional[int] = None,
    force: bool = False,
    language: str = "auto",
) -> None:
    """Run optional local Jais-ASR over the segment manifest."""
    validate_optional_asr_setup(run_jais_asr=True)
    _transcribe_video_optional(
        video_id, "f", "Engine F · local Jais-ASR Egyptian Arabic",
        lambda path: transcribe_jais_asr_api(path, language="EG" if language == "auto" else language),
        limit=limit, force=force,
        continue_on_error=True,
    )


def _generation_diagnostics(outputs, inputs, model, max_new_tokens: int) -> Tuple[int, bool]:
    """Return generated-token count and whether generation stopped at its cap."""
    sequences = getattr(outputs, "sequences", outputs) #"Give me outputs.sequences if available; otherwise, just use outputs."
    shape = getattr(sequences, "shape", ())            #We're asking for the shape attribute of sequences. shape = (number of outputs,number of positions in each output). If sequences doesn't have a shape attribute, we default to an empty tuple ().
    if not shape:
        return 0, False
  #We're extracting the number of token positions in the generated sequence, as the last dimension of the shape tuple(negative index means counting from the end.)
    
    sequence_length = int(shape[-1]) #everything in the final sequence.
  
    decoder_inputs = inputs.get("decoder_input_ids") #IDs supplied to the decoder as its initial input.
    if decoder_inputs is not None:
        prompt_length = int(decoder_inputs.shape[-1]) #the number of positions already supplied to the decoder before generation began.
    else:
        # Encoder-decoder generation normally begins with one decoder-start token.
        prompt_length = 1 if getattr(model, "generation_config", None) is not None else 0

    generated_tokens = max(0, sequence_length - prompt_length) #tells us how many new tokens were generated.
    if generated_tokens < max_new_tokens:
        return generated_tokens, False

    # EOS at the final position means the model ended normally on the last
    # permitted token. Otherwise the transcript may have been cut off.
    generation_config = getattr(model, "generation_config", None)
    eos_token_id = getattr(generation_config, "eos_token_id", None)
    if eos_token_id is None:
        eos_token_id = getattr(getattr(model, "config", None), "eos_token_id", None)
    if isinstance(eos_token_id, (tuple, list, set)):
        eos_ids = {int(token_id) for token_id in eos_token_id}
    elif eos_token_id is None:
        eos_ids = set()
    else:
        eos_ids = {int(eos_token_id)}

    try:
        last_token = int(sequences[0, -1])
    except (IndexError, TypeError, ValueError):
        last_token = None
    return generated_tokens, last_token not in eos_ids



def _transcript_quality_flags(text: str) -> List[str]:
    """Flag obvious decoder degeneration without changing the raw transcript."""

    flags = []
    words = text.split()

    # ---------------------------------------------------------
    # 1. Detect consecutive repetition of the same word.
    # ---------------------------------------------------------

    longest_word_run = 1
    current_word_run = 1

    for previous, current in zip(words, words[1:]):
        current_word_run = current_word_run + 1 if current == previous else 1
        longest_word_run = max(longest_word_run, current_word_run)

    if longest_word_run >= 8:
        flags.append("repetition_loop")

    # ---------------------------------------------------------
    # 2. Detect unusually long consecutive character repetition.
    # ---------------------------------------------------------

    longest_char_run = 1
    current_char_run = 1

    visible = [char for char in text if not char.isspace()]

    for previous, current in zip(visible, visible[1:]):
        current_char_run = current_char_run + 1 if current == previous else 1
        longest_char_run = max(longest_char_run, current_char_run)

    if longest_char_run >= 12:
        flags.append("character_loop")

    # ---------------------------------------------------------
    # 3. Detect extremely long words with very few unique characters.
    # ---------------------------------------------------------

    if any(len(word) >= 40 and len(set(word)) <= 3 for word in words):
        flags.append("character_loop")

    return sorted(set(flags))

# ============================================================
# 11. TRANSCRIBE ALL SEGMENTS — ENGINE A
# ============================================================

def transcribe_video(
    video_id: str,
    model=None,
    limit: Optional[int] = None,
    force: bool = False,
    language: str = WHISPER_LANGUAGE,
) -> None:
    """
    Run Engine A on every segment belonging to a video.

    If force=False, segments that already have a non-empty
    Engine A transcript are skipped.
    """

    path = transcripts_path(video_id)
    records = load_records(path)

    own_model = model is None

    if own_model:
        model = load_whisper()

    processed = 0
    skipped = 0

    try:
        #record is the metadata dictionary
        for record in records:

            if limit is not None and processed >= limit:
                break

            existing_text = record.get("asr_a_text")

            if not force and existing_text:
                skipped += 1
                continue

            segment_id = record.get("segment_id", "unknown")
            wav_path = find_segment_audio(video_id, record)     #the filesystem path to the actual audio file.

            print(f"\n[Engine A] {segment_id}")

            result = transcribe_whisper(model, wav_path, language=language)
            if record.get("whisper_word_timestamps"):
                result.pop("whisper_word_timestamps", None)
            elif result.get("whisper_word_timestamps"):
                offset = float(record.get("start_sec") or 0.0)
                if offset:
                    result["whisper_word_timestamps"] = [
                        {
                            **word,
                            "start_sec": float(word["start_sec"]) + offset,
                            "end_sec": float(word["end_sec"]) + offset,
                        }
                        for word in result["whisper_word_timestamps"]
                    ]

            record.update(result)  #adds the key-value pairs from result to record, replacing existing values with matching keys.

            processed += 1

            print(f"Transcript: {result['asr_a_text']}")

#Periodically save the updated transcript records to disk after every SAVE_EVERY_N segments processed. 
# #This ensures that progress is not lost in case of interruptions or errors during processing.
            if processed % SAVE_EVERY_N == 0:
                save_records(path, records)
                print("Progress saved.")

        save_records(path, records)  #ensure the remaining changes are saved, even if the final processed count wasn't a multiple of SAVE_EVERY_N.

#if function loaded a model itself, it deletes the local reference and calls unload_model() to help release memory.
#finally executes whether the try block finishes normally or exits because of an exception.
    finally:
        if own_model:
            del model
            unload_model()

    print(
        f"\nEngine A finished for {video_id}. "
        f"Processed: {processed}, skipped: {skipped}"
    )


# ============================================================
# 12. TRANSCRIBE ALL SEGMENTS — ENGINE B
# ============================================================

def transcribe_video_b(
    video_id: str,
    processor=None,
    model=None,
    limit: Optional[int] = None,
    force: bool = False,
    language: str = WHISPER_LANGUAGE,
) -> None:
    """
    Run local Cohere Transcribe Arabic on every segment.

    If force=False, segments that already have a non-empty
    Engine B transcript are skipped.

    Engine A fields are preserved.
    """

    path = transcripts_path(video_id)
    records = load_records(path)

    own_model = processor is None or model is None
    loaded_model = False

    processed = 0
    skipped = 0

    try:
        for record in records:

            if limit is not None and processed >= limit:
                break

            existing_text = record.get("asr_b_text")

            if not force and existing_text:
                skipped += 1
                continue

            segment_id = record.get("segment_id", "unknown")
            wav_path = find_segment_audio(video_id, record)

            print(f"\n[Engine B] {segment_id}")

            detected_language = str(record.get("asr_a_language") or "").lower().split("-")[0]
            target_language = (
                language if language in SUPPORTED_COHERE_LANGUAGES
                else detected_language
            )
            if target_language not in SUPPORTED_COHERE_LANGUAGES:
                #segment was skipped because its language isn't supported.Cohere was not called.
                result = {
                    "asr_b_engine": COHERE_ENGINE_TAG,
                    "asr_b_text": "",
                    "asr_b_confidence": None,
                    "asr_b_language": None,
                    "asr_b_language_mode": language,
                    "asr_b_status": "unsupported_language",
                    "asr_b_generated_tokens": 0,
                    "asr_b_hit_token_limit": False,
                    "asr_b_quality_flags": ["unsupported_language"],
                }
                print(
                    "Cohere skipped: Whisper detected an unsupported language "
                    f"({detected_language or 'unknown'})."
                )
            else:
                if own_model and not loaded_model:
                    processor, model = load_cohere()
                    loaded_model = True
                result = transcribe_cohere(
                    processor,
                    model,
                    wav_path,
                    language=target_language,
                    language_mode=language,
                )

            record.update(result)

            processed += 1

            print(f"Transcript: {result['asr_b_text']}")

            if processed % SAVE_EVERY_N == 0:
                save_records(path, records)
                print("Progress saved.")

        save_records(path, records)

    finally:
        if loaded_model:
            del model
            del processor
            unload_model()

    print(
        f"\nEngine B finished for {video_id}. "
        f"Processed: {processed}, skipped: {skipped}"
    )


# ============================================================
# 13. RUN THE SELECTED ENGINE(S)
# ============================================================

def run_engines(
    video_ids: List[str],
    engines: str = "a",
    limit: Optional[int] = None,
    force: bool = False,
    language: str = WHISPER_LANGUAGE,
) -> None:
    """
    Run Engine A, Engine B, or both.

    When both are selected, Engine A is unloaded before
    Engine B is loaded to reduce GPU memory pressure.
    """

    if engines not in ("a", "b", "both"):
        raise ValueError("engines must be 'a', 'b', or 'both'")
    if language not in ("auto", "ar", "en"):
        raise ValueError("language must be 'auto', 'ar', or 'en'")

    for video_id in video_ids:

        print("\n" + "=" * 65)
        print(f"PROCESSING VIDEO: {video_id}")
        print("=" * 65)

        if engines in ("a", "both"):

            print("\nStarting Engine A...")

            transcribe_video(
                video_id,
                limit=limit,
                force=force,
                language=language,
            )

            unload_model()

        if engines in ("b", "both"):

            print("\nStarting Engine B...")

            transcribe_video_b(
                video_id,
                limit=limit,
                force=force,
                language=language,
            )

            unload_model()


# ============================================================
# 14. FIND VIDEO IDS
# ============================================================

def discover_video_ids() -> List[str]:
    """Find all transcript metadata files and extract video IDs."""

    if not METADATA_DIR.exists():
        return []

    suffix = "_transcripts.json"

    video_ids = []

    for path in sorted(METADATA_DIR.glob(f"*{suffix}")):
        video_ids.append(path.name[:-len(suffix)])

    return video_ids


# ============================================================
# 15. COMMAND-LINE INTERFACE
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="Arabic speech corpus transcription"
    )

    parser.add_argument(
        "--video-id",
        type=str,
        default=None,
        help="Process one video ID. If omitted, process all videos.",
    )

    parser.add_argument(
        "--engine",
        choices=["a", "b", "both"],
        default="a",
        help="Select Engine A, Engine B, or both.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of segments to process per video.",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-transcribe segments that already have transcripts.",
    )

    parser.add_argument(
        "--language",
        choices=["auto", "ar", "en"],
        default="auto",
        help="Auto-detect Arabic/English, or force Arabic or English.",
    )

    args = parser.parse_args()

    if args.video_id:
        video_ids = [args.video_id]
    else:
        video_ids = discover_video_ids()

    if not video_ids:
        print("No transcript metadata files were found.")
        return

    print("=" * 65)
    print("ARABIC SPEECH CORPUS — TRANSCRIPTION")
    print("=" * 65)

    print(f"Videos found: {len(video_ids)}")
    print(f"Selected engine: {args.engine}")
    print(f"Segment limit: {args.limit or 'No limit'}")
    print(f"Force re-transcription: {args.force}")

    start_time = time.time()

    run_engines(
        video_ids=video_ids,
        engines=args.engine,
        limit=args.limit,
        force=args.force,
        language=args.language,
    )

    elapsed = time.time() - start_time

    print("\n" + "=" * 65)
    print("TRANSCRIPTION COMPLETE")
    print(f"Elapsed time: {elapsed / 60:.2f} minutes")
    print("=" * 65)


if __name__ == "__main__":
    main()
