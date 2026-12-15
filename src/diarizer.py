"""Optional local speaker diarization and speaker-turn transcription."""

import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA_DIR = PROJECT_ROOT / "metadata"
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"


def diarize_recording(
    audio_path: Path,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    token: Optional[str] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Diarize an entire recording and return absolute timestamped speaker turns."""
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Diarization audio not found: {audio_path}")
    if min_speakers is not None and min_speakers < 1:
        raise ValueError("min_speakers must be at least 1.")
    if max_speakers is not None and max_speakers < 1:
        raise ValueError("max_speakers must be at least 1.")
    if min_speakers and max_speakers and min_speakers > max_speakers:
        raise ValueError("min_speakers cannot exceed max_speakers.")

    token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not token:
        raise RuntimeError(
            "Set HF_TOKEN after accepting the pyannote/speaker-diarization-community-1 "
            "model conditions on Hugging Face."
        )
    python = os.environ.get("DIARIZATION_PYTHON") or sys.executable
    worker = Path(__file__).with_name("diarization_worker.py")
    with tempfile.TemporaryDirectory(prefix="speaker_diarization_") as temp_dir:
        output_path = Path(temp_dir) / "result.json"
        command = [
            python, str(worker),
            "--audio", str(audio_path.resolve()),
            "--output", str(output_path),
            "--device", device,
        ]
        if min_speakers is not None:
            command.extend(["--min-speakers", str(min_speakers)])
        if max_speakers is not None:
            command.extend(["--max-speakers", str(max_speakers)])
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=7200,
            env={**os.environ, "HF_TOKEN": token}, check=False,
        )
        if completed.returncode:
            detail = (completed.stderr or completed.stdout or "no diagnostic output").strip()
            if "No module named 'pyannote'" in detail or "No module named \"pyannote\"" in detail:
                raise RuntimeError(
                    "Speaker diarization dependencies are missing. Create the optional "
                    "environment from requirements-diarization.txt and set "
                    "DIARIZATION_PYTHON to its python.exe. Details: " + detail[-1200:]
                )
            raise RuntimeError(f"Speaker diarization failed: {detail[-2000:]}")
        if not output_path.is_file():
            raise RuntimeError("Diarization worker finished without producing its JSON result.")
        return json.loads(output_path.read_text(encoding="utf-8"))


def map_turns_to_segments(
    turns: Sequence[Dict[str, Any]], segments: Sequence[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Attach each overlapping diarized turn to its exported segment."""
    mapped_segments = []
    for source_segment in segments:
        segment = dict(source_segment)
        segment_start = float(segment.get("start_sec", 0.0))
        segment_end = float(segment.get("end_sec", segment_start))
        mapped_turns = []
        for turn in turns:
            start = max(segment_start, float(turn["start_sec"]))
            end = min(segment_end, float(turn["end_sec"]))
            if end - start < 0.05:
                continue
            mapped_turns.append({
                "turn_id": f"{segment.get('segment_id', 'segment')}_turn_{len(mapped_turns) + 1:03d}",
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "start_in_clip_sec": round(start - segment_start, 3),
                "end_in_clip_sec": round(end - segment_start, 3),
                "speaker_id": str(turn["speaker_id"]),
                "text": "",
            })
        for turn in mapped_turns:
            turn["overlaps_other_speaker"] = any(
                other["speaker_id"] != turn["speaker_id"]
                and min(turn["end_sec"], other["end_sec"])
                > max(turn["start_sec"], other["start_sec"])
                for other in mapped_turns
            )
        segment["speaker_turns"] = mapped_turns
        mapped_segments.append(segment)
    return mapped_segments


def transcribe_turn_text(
    audio_path: Path,
    segments: Sequence[Dict[str, Any]],
    model,
    language: str = "auto",
    padding_sec: float = 0.12,
    segment_languages: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Transcribe each speaker turn with an existing faster-whisper model."""
    from src.transcriber import transcribe_whisper

    audio_path = Path(audio_path)
    audio, sample_rate = sf.read(str(audio_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sample_rate != 16000:
        from math import gcd
        from scipy.signal import resample_poly
        divisor = gcd(int(sample_rate), 16000)
        audio = resample_poly(audio, 16000 // divisor, int(sample_rate) // divisor).astype(np.float32)
        sample_rate = 16000
    updated_segments = []
    with tempfile.TemporaryDirectory(prefix="speaker_turns_") as temp_dir:
        temp_dir = Path(temp_dir)
        for source_segment in segments:
            segment = dict(source_segment)
            segment_start = float(segment.get("start_sec", 0.0))
            segment_end = float(segment.get("end_sec", segment_start))
            updated_turns = []
            for turn_index, source_turn in enumerate(segment.get("speaker_turns", []), start=1):
                turn = dict(source_turn)
                start = max(segment_start, float(turn["start_sec"]) - padding_sec)
                end = min(segment_end, float(turn["end_sec"]) + padding_sec)
                if end - start < 0.18:
                    turn["text"] = ""
                    updated_turns.append(turn)
                    continue
                crop = audio[int(start * sample_rate):int(end * sample_rate)]
                if crop.size == 0:
                    turn["text"] = ""
                    updated_turns.append(turn)
                    continue
                crop_path = temp_dir / f"{segment.get('segment_id', 'segment')}_{turn_index:03d}.wav"
                sf.write(str(crop_path), crop, sample_rate, subtype="PCM_16")
                turn_language = language
                if turn_language == "auto":
                    turn_language = (segment_languages or {}).get(
                        segment.get("segment_id"), "auto"
                    ) or "auto"
                result = transcribe_whisper(model, crop_path, language=turn_language)
                turn["text"] = result.get("asr_a_text", "")
                turn["transcription_engine"] = "faster-whisper-large-v3-turbo"
                turn["transcription_language"] = result.get("asr_a_language")
                updated_turns.append(turn)
            segment["speaker_turns"] = updated_turns
            updated_segments.append(segment)
    return updated_segments


def transcribe_turns_with_engine(
    audio_path: Path,
    segments: Sequence[Dict[str, Any]],
    engine: str,
    language: str = "auto",
    padding_sec: float = 0.12,
    progress_callback=None,
) -> List[Dict[str, Any]]:
    """Transcribe diarized turns with the selected project ASR engine."""
    from src import transcriber

    engine = engine.lower().strip()
    supported = {"whisper", "cohere", "gemma", "gemini", "jais"}
    if engine not in supported:
        raise ValueError(f"Unknown turn transcription engine: {engine}")

    whisper_model = cohere_processor = cohere_model = gemini_client = None
    try:
        if engine == "whisper":
            whisper_model = transcriber.load_whisper()
        elif engine == "cohere":
            cohere_processor, cohere_model = transcriber.load_cohere()
        elif engine == "gemini":
            ready, message = transcriber.gemini_setup_status()
            if not ready:
                raise RuntimeError(message)
            gemini_client = transcriber._new_gemini_client(os.getenv("GEMINI_API_KEY", "").strip())

        audio_path = Path(audio_path)
        audio, sample_rate = sf.read(str(audio_path), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sample_rate != 16000:
            from math import gcd
            from scipy.signal import resample_poly
            divisor = gcd(int(sample_rate), 16000)
            audio = resample_poly(audio, 16000 // divisor, int(sample_rate) // divisor).astype(np.float32)
            sample_rate = 16000

        updated_segments = []
        turn_total = sum(len(segment.get("speaker_turns", [])) for segment in segments)
        turn_number = 0
        with tempfile.TemporaryDirectory(prefix="speaker_turns_asr_") as temp_dir:
            temp_dir = Path(temp_dir)
            for source_segment in segments:
                segment = dict(source_segment)
                segment_start = float(segment.get("start_sec", 0.0))
                segment_end = float(segment.get("end_sec", segment_start))
                updated_turns = []
                for turn_index, source_turn in enumerate(segment.get("speaker_turns", []), start=1):
                    turn_number += 1
                    turn = dict(source_turn)
                    start = max(segment_start, float(turn["start_sec"]) - padding_sec)
                    end = min(segment_end, float(turn["end_sec"]) + padding_sec)
                    try:
                        if end - start < 0.18:
                            raise ValueError("Speaker turn is too short to transcribe.")
                        crop = audio[int(start * sample_rate):int(end * sample_rate)]
                        if crop.size == 0:
                            raise ValueError("Speaker turn audio is empty.")
                        crop_path = temp_dir / f"{segment.get('segment_id', 'segment')}_{turn_index:03d}.wav"
                        sf.write(str(crop_path), crop, sample_rate, subtype="PCM_16")
                        if engine == "whisper":
                            result = transcriber.transcribe_whisper(whisper_model, crop_path, language=language)
                            text = result.get("asr_a_text", "")
                            detected_language = result.get("asr_a_language")
                            engine_tag = transcriber.WHISPER_ENGINE_TAG
                        elif engine == "cohere":
                            cohere_language = language if language in transcriber.SUPPORTED_COHERE_LANGUAGES else "ar"
                            result = transcriber.transcribe_cohere(
                                cohere_processor, cohere_model, crop_path,
                                language=cohere_language, language_mode=language,
                            )
                            text = result.get("asr_b_text", "")
                            detected_language = result.get("asr_b_language")
                            engine_tag = transcriber.COHERE_ENGINE_TAG
                        elif engine == "gemma":
                            result = transcriber.transcribe_gemma4(crop_path, language=language)
                            text = result.get("asr_c_text", "")
                            detected_language = result.get("asr_c_language")
                            engine_tag = transcriber.GEMMA_ENGINE_TAG
                        elif engine == "gemini":
                            result = transcriber.transcribe_gemini_api(
                                crop_path, client=gemini_client, language=language,
                            )
                            text = result.get("asr_d_text", "")
                            detected_language = result.get("asr_d_language")
                            engine_tag = transcriber.GEMINI_ENGINE_TAG
                        else:
                            jais_language = "EG" if language in ("auto", "ar") else language
                            result = transcriber.transcribe_jais_asr_api(crop_path, language=jais_language)
                            text = result.get("asr_f_text", "")
                            detected_language = result.get("asr_f_language")
                            engine_tag = transcriber.JAIS_ASR_ENGINE_TAG
                        turn["text"] = text or ""
                        turn["transcription_engine"] = engine_tag
                        turn["transcription_language"] = detected_language or language
                        turn.pop("transcription_error", None)
                    except Exception as exc:
                        turn["text"] = ""
                        turn["transcription_engine"] = engine
                        turn["transcription_language"] = language
                        turn["transcription_error"] = str(exc)
                    updated_turns.append(turn)
                    if progress_callback:
                        progress_callback(turn_number, turn_total, segment.get("segment_id"), turn)
                segment["speaker_turns"] = updated_turns
                segment["speaker_turn_asr_engine"] = engine
                updated_segments.append(segment)
        return updated_segments
    finally:
        if whisper_model is not None:
            del whisper_model
            transcriber.unload_model()
        if cohere_model is not None:
            del cohere_model
            del cohere_processor
            transcriber.unload_model()


def save_diarization(video_id: str, result: Dict[str, Any], metadata_dir: Path = METADATA_DIR) -> Path:
    """Write full-recording diarization metadata atomically."""
    metadata_dir = Path(metadata_dir)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    output_path = metadata_dir / f"{video_id}_diarization.json"
    temp_path = output_path.with_name(output_path.name + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    temp_path.replace(output_path)
    return output_path
