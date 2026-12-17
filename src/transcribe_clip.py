"""
transcribe_clip.py - transcribe already-segmented audio, nothing else.

Engines:
    a = faster-whisper large-v3-turbo (local, CUDA)
    b = Cohere Transcribe Arabic (local, CUDA or CPU)
    c = Gemma 4 audio via llama.cpp CLI (local, clips <= 30 s)
    d = Gemini API (cloud, needs GEMINI_API_KEY + google-genai)
    f = Jais-ASR via a running local llama.cpp server

    --engine accepts a, b, c, d, f, both (a+b), or all (every engine).
    With "all", an engine that is not set up is reported and skipped
    instead of stopping the run. Gemini is included in "all" and uploads
    clips to Google's API.

Usage:
    python transcribe_clip.py clip.wav
    python transcribe_clip.py clip.wav --engine all --language ar
    python transcribe_clip.py clip.wav --engine both --language ar
    python transcribe_clip.py segments_folder/ --engine b
    python transcribe_clip.py a.wav b.wav --out results.json

Each input is a file or a folder (folders are searched for audio files).
No metadata JSON, segmentation, or other pipeline steps are used.
"""

import argparse
import gc
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# ------------------------------------------------------------
# Windows: make the pip-installed CUDA DLLs discoverable
# ------------------------------------------------------------
_DLL_HANDLES = []
if sys.platform == "win32":
    site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    cuda_dll_dirs = [
        site_packages / "nvidia" / "cublas" / "bin",
        site_packages / "nvidia" / "cudnn" / "bin",
        site_packages / "nvidia" / "cuda_runtime" / "bin",
    ]
    for d in cuda_dll_dirs:
        if d.is_dir():
            _DLL_HANDLES.append(os.add_dll_directory(str(d)))
    os.environ["PATH"] = (
        os.pathsep.join(str(p) for p in cuda_dll_dirs if p.is_dir())
        + os.pathsep
        + os.environ["PATH"]
    )

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}

WHISPER_MODEL = "large-v3-turbo"
WHISPER_BEAM_SIZE = 5
COHERE_MODEL = "CohereLabs/cohere-transcribe-arabic-07-2026"
COHERE_MAX_NEW_TOKENS = 256

GEMMA_HF_MODEL = "google/gemma-4-E2B-it-qat-q4_0-gguf"
GEMMA_MAX_AUDIO_SECONDS = 30

GEMINI_ASR_MODEL = os.getenv("GEMINI_ASR_MODEL", "gemini-3.5-transcribe").strip()
GEMINI_ASR_TIMEOUT_MS = 300_000

JAIS_ASR_DEFAULT_URL = "http://127.0.0.1:8080"


# ------------------------------------------------------------
# Audio loading (mono, 16 kHz, float32)
# ------------------------------------------------------------
def load_audio(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        try:
            from math import gcd
            from scipy.signal import resample_poly

            g = gcd(sr, SAMPLE_RATE)
            audio = resample_poly(
                audio, SAMPLE_RATE // g, sr // g
            ).astype("float32")
        except ImportError:
            n = int(len(audio) * SAMPLE_RATE / sr)
            audio = np.interp(
                np.linspace(0, len(audio) - 1, n),
                np.arange(len(audio)),
                audio,
            ).astype("float32")
    return audio


def collect_files(inputs):
    files = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files.extend(
                sorted(
                    f for f in p.rglob("*")
                    if f.is_file() and f.suffix.lower() in AUDIO_EXTS
                )
            )
        elif p.is_file():
            if p.suffix.lower() in AUDIO_EXTS:
                files.append(p)
            else:
                print(f"Skipping (unsupported audio extension): {p}")
        else:
            print(f"Skipping (not found): {p}")
    return files


def free_gpu():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# ------------------------------------------------------------
# Engine A: faster-whisper
# ------------------------------------------------------------
def run_whisper(files, language):
    from faster_whisper import WhisperModel

    print(f"Loading Whisper ({WHISPER_MODEL})...")
    model = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")
    results = {}
    for f in files:
        segments, info = model.transcribe(
            load_audio(f),
            language=None if language == "auto" else language,
            beam_size=WHISPER_BEAM_SIZE,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        results[f] = {"text": text, "language": info.language}
        print(f"[Whisper] {f.name}: {text}")
    del model
    free_gpu()
    return results


# ------------------------------------------------------------
# Engine B: Cohere Transcribe Arabic (local)
# ------------------------------------------------------------
def run_cohere(files, language):
    import torch
    from transformers import AutoProcessor, CohereAsrForConditionalGeneration

    lang = "ar" if language == "auto" else language
    if lang not in ("ar", "en"):
        raise ValueError("Cohere supports only 'ar' or 'en'.")

    cuda = torch.cuda.is_available()
    print(f"Loading Cohere ({COHERE_MODEL}) on {'GPU' if cuda else 'CPU'}...")
    processor = AutoProcessor.from_pretrained(COHERE_MODEL)
    model = CohereAsrForConditionalGeneration.from_pretrained(
        COHERE_MODEL,
        torch_dtype=torch.float16 if cuda else torch.float32,
        device_map="auto" if cuda else None,
    )
    if not cuda:
        model = model.to("cpu")
    model.eval()

    results = {}
    for f in files:
        inputs = processor(
            load_audio(f),
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            language=lang,
        )
        inputs.to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=COHERE_MAX_NEW_TOKENS)
        decoded = processor.decode(out, skip_special_tokens=True)
        text = decoded[0] if isinstance(decoded, (list, tuple)) and decoded else decoded
        text = str(text).strip()
        results[f] = {"text": text, "language": lang}
        print(f"[Cohere]  {f.name}: {text}")
    del model, processor
    free_gpu()
    return results


# ------------------------------------------------------------
# Engine C: Gemma 4 audio through llama.cpp CLI
# ------------------------------------------------------------
def run_gemma(files, language):
    cli = os.environ.get("LLAMA_CLI_PATH", "").strip() or shutil.which("llama-cli")
    exe = [cli] if cli else []
    if not exe and shutil.which("llama"):
        exe = [shutil.which("llama"), "cli"]
    if not exe:
        raise RuntimeError(
            "Gemma needs llama.cpp: put llama-cli on PATH or set LLAMA_CLI_PATH."
        )

    language_name = {"ar": "Arabic", "en": "English"}.get(language)
    prompt = (
        f"Transcribe the following speech segment in {language_name} into "
        f"{language_name} text. "
        if language_name
        else "Transcribe the following speech segment in its original language. "
    ) + "Only output the transcription, with no newlines. When transcribing numbers, write digits."

    results = {}
    for f in files:
        try:
            duration = float(sf.info(str(f)).duration)
            if duration > GEMMA_MAX_AUDIO_SECONDS:
                raise ValueError(
                    f"clip is {duration:.1f}s; Gemma is limited to "
                    f"{GEMMA_MAX_AUDIO_SECONDS}s"
                )
            command = exe + [
                "-hf", os.environ.get("GEMMA4_GGUF_MODEL", GEMMA_HF_MODEL),
                "--audio", str(f.resolve()), "-p", prompt,
                "-n", "256", "-c", "8192", "-rea", "off", "--single-turn",
                "--simple-io", "--no-display-prompt", "--no-show-timings",
                "--log-disable",
            ]
            done = subprocess.run(command, capture_output=True, timeout=600, check=False)
            if done.returncode:
                detail = (done.stderr or done.stdout or b"").decode(
                    "utf-8-sig", "replace"
                )
                raise RuntimeError(detail.strip()[-600:])
            output = (done.stdout or b"").decode("utf-8-sig", errors="replace")
            if prompt in output:
                output = output.rsplit(prompt, 1)[-1]
            elif "Loaded media from " in output:
                output = output.rsplit("Loaded media from ", 1)[-1]
                lines = output.splitlines()
                for i, line in enumerate(lines):
                    if line.lstrip().startswith(">"):
                        output = "\n".join(lines[i + 1:])
                        break
            for deco in ("[ Prompt:", "Exiting..."):
                if deco in output:
                    output = output.split(deco, 1)[0]
            text = " ".join(output.split()).strip()
            if not text:
                raise RuntimeError("empty transcript")
            results[f] = {"text": text}
            print(f"[Gemma]   {f.name}: {text}")
        except Exception as exc:
            results[f] = {"error": str(exc)}
            print(f"[Gemma]   {f.name}: FAILED - {exc}")
    return results


# ------------------------------------------------------------
# Engine D: Gemini API (cloud)
# ------------------------------------------------------------
def run_gemini(files, language):
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY to use Gemini.")
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError("Install the google-genai package to use Gemini.") from exc

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            api_version="v1beta",
            timeout=GEMINI_ASR_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(
                attempts=3, initial_delay=3.0, max_delay=10.0, exp_base=2.0,
                jitter=0.2, http_status_codes=[500, 502, 503, 504],
            ),
        ),
    )
    config = {"mode": {"type": "verbatim"}}
    if language == "ar":
        config["language_codes"] = ["ar-EG"]
    elif language == "en":
        config["language_codes"] = ["en-US"]

    results = {}
    try:
        for f in files:
            uploaded = None
            try:
                uploaded = client.files.upload(file=f)
                response = client.interactions.create(
                    model=GEMINI_ASR_MODEL,
                    input=[{
                        "type": "audio",
                        "uri": uploaded.uri,
                        "mime_type": uploaded.mime_type or "audio/wav",
                    }],
                    generation_config={"transcription_config": config},
                    timeout=GEMINI_ASR_TIMEOUT_MS / 1000,
                )
                text = " ".join((response.output_text or "").split()).strip()
                if not text:
                    raise RuntimeError("empty transcript")
                results[f] = {"text": text}
                print(f"[Gemini]  {f.name}: {text}")
            except Exception as exc:
                results[f] = {"error": str(exc)}
                print(f"[Gemini]  {f.name}: FAILED - {exc}")
            finally:
                if uploaded is not None and getattr(uploaded, "name", None):
                    try:
                        client.files.delete(name=uploaded.name)
                    except Exception:
                        pass
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()
    return results


# ------------------------------------------------------------
# Engine F: Jais-ASR (local llama.cpp server, Egyptian Arabic)
# ------------------------------------------------------------
def run_jais(files, language):
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError("Install 'requests' to use Jais-ASR.") from exc

    if language == "en":
        raise ValueError("Jais-ASR is configured for Egyptian Arabic; use --language ar or auto.")

    base_url = os.getenv("JAIS_ASR_BASE_URL", JAIS_ASR_DEFAULT_URL).strip().rstrip("/")
    try:
        health = requests.get(f"{base_url}/health", timeout=(0.5, 1.5))
        if not health.ok:
            raise RuntimeError(f"HTTP {health.status_code}")
    except Exception as exc:
        raise RuntimeError(
            f"Jais-ASR server not reachable at {base_url}. Start it first. ({exc})"
        ) from exc

    code = "EG"
    results = {}
    for f in files:
        try:
            mime_type = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            with f.open("rb") as fh:
                response = requests.post(
                    f"{base_url}/v1/audio/transcriptions",
                    files={"file": (f.name, fh, mime_type)},
                    data={"language": code},
                    timeout=(10, 300),
                )
            if not response.ok:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
            try:
                text = str(response.json().get("text", "")).strip()
            except ValueError:
                text = response.text.strip()
            text = " ".join(text.split())
            text = re.sub(r"^\[EG\]\s*", "", text, count=1, flags=re.IGNORECASE)
            if not text:
                raise RuntimeError("empty transcript")
            results[f] = {"text": text}
            print(f"[Jais]    {f.name}: {text}")
        except Exception as exc:
            results[f] = {"error": str(exc)}
            print(f"[Jais]    {f.name}: FAILED - {exc}")
    return results


# ------------------------------------------------------------
# CLI
# ------------------------------------------------------------
ENGINES = {
    "a": ("whisper", run_whisper),
    "b": ("cohere", run_cohere),
    "c": ("gemma", run_gemma),
    "d": ("gemini", run_gemini),
    "f": ("jais", run_jais),
}


def main():
    ap = argparse.ArgumentParser(description="Transcribe already-segmented audio.")
    ap.add_argument("inputs", nargs="+", help="Audio file(s) or folder(s)")
    ap.add_argument(
        "--engine",
        choices=["a", "b", "c", "d", "f", "both", "all"],
        default="a",
        help="a=Whisper, b=Cohere, c=Gemma, d=Gemini, f=Jais, both=a+b, all=every engine (includes cloud Gemini)",
    )
    ap.add_argument("--language", choices=["auto", "ar", "en"], default="auto")
    ap.add_argument("--out", help="Optional JSON file to save results to")
    args = ap.parse_args()

    files = collect_files(args.inputs)
    if not files:
        sys.exit("No audio files found.")
    print(f"{len(files)} file(s) to transcribe.\n")

    if args.engine == "all":
        selected = list(ENGINES)
    elif args.engine == "both":
        selected = ["a", "b"]
    else:
        selected = [args.engine]

    out_path = Path(args.out).resolve() if args.out else None
    if out_path:
        input_paths = {f.resolve() for f in files}
        if out_path in input_paths:
            sys.exit(f"Output path would overwrite an input audio file: {out_path}")

    combined = {str(f): {} for f in files}
    skipped = {}

    for key in selected:
        name, runner = ENGINES[key]
        print(f"\n=== Engine {key.upper()} ({name}) ===")
        try:
            results = runner(files, args.language)
        except Exception as exc:
            # A single selected engine should fail loudly; with multiple engines,
            # report the problem and move on to the next engine.
            if len(selected) == 1:
                raise
            skipped[name] = str(exc)
            print(f"[{name}] skipped: {exc}")
            free_gpu()
            continue
        for f, r in results.items():
            combined[str(f)][name] = r

    if skipped:
        print("\nEngines skipped:")
        for name, reason in skipped.items():
            print(f"  - {name}: {reason}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(combined, fh, ensure_ascii=False, indent=2)
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()