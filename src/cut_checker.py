"""
src/cut_checker.py
==================
Audit already-cut audio clips and flag the ones that were cut mid-word.

Every clip edge (start and end) gets a risk score from 0 (clean) to 1 (almost
certainly cut mid-word), blended from two kinds of evidence:

1. ACOUSTIC risk
   A clean cut lands in a pause, so the outermost ~40 ms should be well below
   the clip's own speech level (75th percentile of 20 ms frame energy - the
   same measure src/segmenter.py uses). Risk is 0 when the edge is
   >= `pause_depth_db` below speech and rises to 1 at `full_risk_db` or less.

2. WHISPER risk (optional)
   Distance between the clip edge and the nearest Whisper word boundary. A
   word starting/ending at the very edge has risk ~1; one >= `whisper_gap_sec`
   away has risk 0 (the segmenter adds ~0.15 s padding, so good clips land
   there). A low word probability makes a close word more suspicious.

   edge risk = w_acoustic * acoustic + w_whisper * whisper
   (acoustic only when no Whisper words are available)

The clip verdict comes from the worse edge:
    OK      risk < review_risk
    REVIEW  review_risk <= risk < flag_risk
    FLAG    risk >= flag_risk   -> likely cut mid-word

This module is deliberately light (numpy + soundfile only; Whisper is imported
lazily) so it never pulls torch / Silero in just to audit clips.
"""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import soundfile as sf

FRAME_SEC = 0.020  # 20 ms analysis frames (same as the segmenter's CUT_FRAME_SAMPLES at 16 kHz)
AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac", ".opus", ".wma", ".webm")


@dataclass(frozen=True)
class CutSettings:
    """All scoring knobs in one place. Defaults mirror the segmenter."""

    pause_depth_db: float = 15.0      # edge must be >= this far below speech to be "clean"
    full_risk_db: float = 5.0         # edge <= this far below speech -> acoustic risk 1.0
    whisper_gap_sec: float = 0.02     # internal-cut padding leaves >= 15 ms pause margin
    w_acoustic: float = 0.6           # blend weights (used only when Whisper words exist)
    w_whisper: float = 0.4
    flag_risk: float = 0.50
    review_risk: float = 0.25
    edge_frames: int = 1              # outermost 20 ms frame (internal cuts leave >= 15 ms)
    speech_percentile: float = 75.0
    min_speech_db: float = -50.0      # below this the whole clip is basically silence

    @property
    def edge_sec(self) -> float:
        return self.edge_frames * FRAME_SEC


DEFAULT_SETTINGS = CutSettings()


# --------------------------------------------------------------------------- #
# Audio + energy
# --------------------------------------------------------------------------- #
def load_audio(path: Path) -> Tuple[np.ndarray, int]:
    """Load as mono float32. Falls back to ffmpeg for formats libsndfile can't read."""
    path = Path(path)
    try:
        audio, sr = sf.read(str(path), dtype="float32")
    except Exception:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "decoded.wav"
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path),
                   "-ac", "1", "-ar", "16000", str(out)]
            try:
                try:
                    from src.audio_extractor import check_ffmpeg_available
                    cmd[0] = check_ffmpeg_available()
                except ImportError:
                    pass
                subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, capture_output=True)
            except (FileNotFoundError, subprocess.CalledProcessError) as exc:
                raise RuntimeError(
                    f"Cannot decode {path.name} (install ffmpeg for this format)"
                ) from exc
            audio, sr = sf.read(str(out), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return np.ascontiguousarray(audio, dtype=np.float32), int(sr)


def frame_energy_db(audio: np.ndarray, frame: int) -> np.ndarray:
    """RMS energy in dBFS for non-overlapping frames (same formula as src/classifier.py)."""
    n = len(audio) // frame
    if n == 0:
        return np.empty(0, dtype=np.float32)
    frames = audio[: n * frame].reshape(n, frame)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return (20.0 * np.log10(np.maximum(rms, 1e-10))).astype(np.float32)


def edge_db(audio: np.ndarray, frame: int, side: str, edge_frames: int = 2) -> float:
    """Mean energy (dBFS) of the outermost `edge_frames` frames at the start or end."""
    n = frame * edge_frames
    chunk = audio[:n] if side == "start" else audio[-n:]
    rms = float(np.sqrt(np.mean(chunk ** 2)))
    return 20.0 * np.log10(max(rms, 1e-10))


# --------------------------------------------------------------------------- #
# Optional Whisper word timestamps
# --------------------------------------------------------------------------- #
_DLL_HANDLES: List[Any] = []


def _register_windows_cuda_dlls() -> None:
    """Register pip-installed NVIDIA CUDA/cuDNN DLL folders on Windows without importing torch."""
    if sys.platform != "win32":
        return
    site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    dll_dirs = [
        site_packages / "nvidia" / "cublas" / "bin",
        site_packages / "nvidia" / "cudnn" / "bin",
        site_packages / "nvidia" / "cuda_runtime" / "bin",
    ]
    existing = [str(d) for d in dll_dirs if d.is_dir()]
    for d in existing:
        _DLL_HANDLES.append(os.add_dll_directory(d))
    if existing:
        os.environ["PATH"] = os.pathsep.join(existing) + os.pathsep + os.environ.get("PATH", "")


class WordTimer:
    """Wraps faster-whisper (or openai-whisper) and returns [{text,start,end,prob}]."""

    def __init__(self, backend: str, model_name: str, language: Optional[str]):
        self.language = language
        self.backend: Optional[str] = None
        self.model = None
        order = ["faster-whisper", "whisper"] if backend == "auto" else [backend]
        errors = []
        cache_root = Path(__file__).resolve().parent.parent / ".cache" / "whisper"
        for name in order:
            try:
                if name == "faster-whisper":
                    _register_windows_cuda_dlls()
                    from faster_whisper import WhisperModel
                    kwargs: Dict[str, Any] = {"device": "auto", "compute_type": "auto"}
                    if cache_root.is_dir():
                        kwargs["download_root"] = str(cache_root)
                    self.model = WhisperModel(model_name, **kwargs)
                else:
                    import whisper
                    self.model = whisper.load_model(model_name)
                self.backend = name
                return
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{name}: {exc}")
        raise RuntimeError("No Whisper backend available -> " + " | ".join(errors))

    def words(self, path: Path) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if self.backend == "faster-whisper":
            segments, _ = self.model.transcribe(
                str(path), language=self.language, word_timestamps=True, vad_filter=False
            )
            for seg in segments:
                for w in seg.words or []:
                    if w.start is None or w.end is None:
                        continue
                    prob = 1.0 if w.probability is None else float(w.probability)
                    out.append({"text": w.word.strip(), "start": float(w.start),
                                "end": float(w.end), "prob": prob})
        else:
            res = self.model.transcribe(str(path), language=self.language, word_timestamps=True)
            for seg in res.get("segments", []):
                for w in seg.get("words", []):
                    if w.get("start") is None or w.get("end") is None:
                        continue
                    out.append({"text": w["word"].strip(), "start": float(w["start"]),
                                "end": float(w["end"]), "prob": float(w.get("probability", 1.0))})
        return sorted(out, key=lambda w: (w["start"], w["end"]))

    def release(self) -> None:
        """Drop the model so GPU/CPU memory can be reclaimed by the caller."""
        self.model = None


def normalize_segment_words(
    words: Iterable[Dict[str, Any]], clip_start_sec: float = 0.0
) -> List[Dict[str, Any]]:
    """Convert pipeline `whisper_word_timestamps` (absolute start_sec/end_sec) to clip-relative words."""
    out: List[Dict[str, Any]] = []
    for w in words:
        s = w.get("start", w.get("start_sec"))
        e = w.get("end", w.get("end_sec"))
        if s is None or e is None:
            continue
        out.append({
            "text": str(w.get("text") or "").strip(),
            "start": float(s) - clip_start_sec,
            "end": float(e) - clip_start_sec,
            "prob": float(w.get("prob", w.get("probability", 1.0))),
        })
    return sorted(out, key=lambda w: (w["start"], w["end"]))


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def acoustic_risk(depth_db: float, cfg: CutSettings = DEFAULT_SETTINGS) -> float:
    span = max(cfg.pause_depth_db - cfg.full_risk_db, 1e-6)
    return float(np.clip((cfg.pause_depth_db - depth_db) / span, 0.0, 1.0))


def whisper_risk(
    word: Dict[str, Any], side: str, duration: float, cfg: CutSettings = DEFAULT_SETTINGS
) -> Tuple[float, float]:
    """Return (gap_sec between word and clip edge, whisper risk 0..1)."""
    gap = word["start"] if side == "start" else duration - word["end"]
    proximity = float(np.clip(1.0 - max(gap, 0.0) / max(cfg.whisper_gap_sec, 1e-6), 0.0, 1.0))
    prob = float(np.clip(word.get("prob", 1.0), 0.0, 1.0))
    return float(gap), proximity * (0.6 + 0.4 * (1.0 - prob))


def verdict_for(risk: float, cfg: CutSettings = DEFAULT_SETTINGS) -> str:
    if risk >= cfg.flag_risk:
        return "FLAG"
    if risk >= cfg.review_risk:
        return "REVIEW"
    return "OK"


_EMPTY_FIELDS = (
    "risk", "start_risk", "end_risk", "start_acoustic_risk", "end_acoustic_risk",
    "start_whisper_risk", "end_whisper_risk", "start_depth_db", "end_depth_db",
    "start_word_gap_sec", "end_word_gap_sec", "speech_level_db",
)


def analyse_audio(
    audio: np.ndarray,
    sr: int,
    name: str = "clip",
    words: Optional[List[Dict[str, Any]]] = None,
    cfg: CutSettings = DEFAULT_SETTINGS,
    notes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Score both edges of one clip. `words` are Whisper words relative to the clip start.

    Keys starting with "_" are private (large / not for reports): use `public()`.
    """
    duration = len(audio) / sr
    frame = max(1, int(round(FRAME_SEC * sr)))
    reasons: List[str] = list(notes or [])
    rec: Dict[str, Any] = {k: None for k in _EMPTY_FIELDS}
    rec.update(file=name, duration_sec=round(duration, 3), used_whisper=False,
               first_word=None, last_word=None, flagged_sides=[], _words=words or [])

    energies = frame_energy_db(audio, frame)
    if len(energies) < 10:
        rec.update(verdict="REVIEW", reasons=reasons + ["clip too short to analyse"])
        return rec

    speech_db = float(np.percentile(energies, cfg.speech_percentile))
    rec["speech_level_db"] = round(speech_db, 1)
    if speech_db < cfg.min_speech_db:
        rec.update(verdict="REVIEW", reasons=reasons + ["clip is (almost) silent - no speech found"])
        return rec

    have_whisper = bool(words)
    rec["used_whisper"] = have_whisper
    if have_whisper:
        rec["first_word"], rec["last_word"] = words[0]["text"], words[-1]["text"]

    edge_risks: Dict[str, float] = {}
    for side in ("start", "end"):
        e_db = edge_db(audio, frame, side, cfg.edge_frames)
        depth = speech_db - e_db
        a_risk = acoustic_risk(depth, cfg)

        w_risk = None
        if have_whisper:
            word = words[0] if side == "start" else words[-1]
            gap, w_risk = whisper_risk(word, side, duration, cfg)
            rec[f"{side}_word_gap_sec"] = round(gap, 3)
            rec[f"{side}_word_prob"] = round(float(word.get("prob", 1.0)), 2)

        risk = a_risk if w_risk is None else cfg.w_acoustic * a_risk + cfg.w_whisper * w_risk
        edge_risks[side] = risk
        rec[f"{side}_edge_db"] = round(e_db, 1)
        rec[f"{side}_depth_db"] = round(depth, 1)
        rec[f"{side}_acoustic_risk"] = round(a_risk, 2)
        rec[f"{side}_whisper_risk"] = None if w_risk is None else round(w_risk, 2)
        rec[f"{side}_risk"] = round(risk, 2)

        if risk >= cfg.review_risk:
            parts = [f"acoustic: edge {depth:.1f} dB below speech (risk {a_risk:.2f})"]
            if w_risk is not None:
                word = words[0] if side == "start" else words[-1]
                parts.append(
                    f"whisper: '{word['text']}' {rec[f'{side}_word_gap_sec']:.2f}s from edge, "
                    f"p={float(word.get('prob', 1.0)):.2f} (risk {w_risk:.2f})")
            reasons.append(f"{side} edge risk {risk:.2f} -> " + "; ".join(parts))

    worst = max(edge_risks.values())
    rec["risk"] = round(worst, 2)
    rec["flagged_sides"] = [s for s, r in edge_risks.items() if r >= cfg.flag_risk]
    rec["verdict"] = verdict_for(worst, cfg)
    rec["reasons"] = reasons
    return rec


def check_file(
    path: Path, timer: Optional[WordTimer] = None, cfg: CutSettings = DEFAULT_SETTINGS
) -> Dict[str, Any]:
    """Load one file, optionally get Whisper words, and score it."""
    path = Path(path)
    audio, sr = load_audio(path)
    words, notes = None, []
    if timer is not None:
        try:
            words = timer.words(path)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"whisper failed: {exc} (acoustic only)")
    return analyse_audio(audio, sr, str(path), words, cfg, notes)


def collect_files(inputs: Iterable[str]) -> List[Path]:
    files: List[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            files.extend(sorted(f for f in p.rglob("*") if f.suffix.lower() in AUDIO_EXTS))
        elif p.is_file():
            files.append(p)
    return files


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
CSV_COLUMNS = [
    "file", "verdict", "risk", "duration_sec", "speech_level_db", "used_whisper",
    "start_risk", "start_acoustic_risk", "start_whisper_risk", "start_depth_db",
    "start_word_gap_sec", "end_risk", "end_acoustic_risk", "end_whisper_risk",
    "end_depth_db", "end_word_gap_sec", "first_word", "last_word", "reasons",
]


def public(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Strip private (underscore) keys so a record is safe to write to JSON/CSV."""
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def to_json_bytes(records: List[Dict[str, Any]]) -> bytes:
    return json.dumps([public(r) for r in records], ensure_ascii=False, indent=2).encode("utf-8")


def to_csv_bytes(records: List[Dict[str, Any]]) -> bytes:
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for rec in records:
        row = public(rec)
        row["reasons"] = " | ".join(row.get("reasons") or [])
        writer.writerow(row)
    return buf.getvalue().encode("utf-8-sig")
