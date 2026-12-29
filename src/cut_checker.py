"""
src/cut_checker.py
==================
Audit already-cut audio clips and flag the ones that were cut mid-word.

Every clip edge (start and end) gets a risk score from 0 (clean) to 1 (almost
certainly cut mid-word), blended from up to three kinds of evidence:

1. ACOUSTIC risk (always available)
   A clean cut lands in a pause, so the outermost `edge_frames` x 20 ms should
   be well below the clip's own speech level (75th percentile of 20 ms frame
   energy - the same measure src/segmenter.py uses).

   * LEVEL: the edge must be quiet by EITHER of two yardsticks, and the more
     forgiving one wins:
       - absolute: >= `pause_depth_db` below speech (risk 1 at `full_risk_db`)
       - relative: far enough down the speech -> noise-floor range of THIS clip
         (`clean_rel` .. `full_rel`). This stops noisy / music-backed files,
         whose pauses never get 15 dB down, from being flagged wholesale.
   * TREND: energy should fall toward the edge. A loud edge that is not
     decaying looks like an abrupt cut.
   * CLICK: a hard cut leaves speech-sized samples at the very last/first
     sample.
   TREND and CLICK only *raise* risk when the LEVEL check is already uneasy.
   They confirm suspicion; they never create a flag from a quiet edge.
   The clip's DC offset is removed first.

2. VAD risk (optional, Silero)
   Speech probability of the outermost windows. A clip edge that Silero still
   considers speech was almost certainly cut inside speech. NOTE: if your
   segmenter picked these cut points with Silero, this signal mostly agrees
   with the segmenter's own decision; it is independent evidence only for
   clips that came from somewhere else.

3. WHISPER risk (optional)
   Distance between the clip edge and the nearest Whisper word boundary. A
   word starting/ending at the very edge has risk ~1; one >= `whisper_gap_sec`
   away has risk 0. Whisper word timestamps are only accurate to roughly
   50-100 ms and a truncated edge word is often dropped entirely, so this is
   supporting evidence and carries the lowest weight.

   edge risk = weighted average of the available signals
   (acoustic weight is scaled down when the clip has little loudness contrast)

The clip verdict comes from the worse edge:
    OK      risk < review_risk
    REVIEW  review_risk <= risk < flag_risk
    FLAG    risk >= flag_risk   -> likely cut mid-word

None of the thresholds are calibrated. Label a few hundred real clips and tune
`flag_risk`, `review_risk` and the weights against them before trusting the
verdicts.

This module is deliberately light (numpy + soundfile only; Whisper, torch and
Silero are imported lazily) so auditing clips never pulls them in unless asked.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import soundfile as sf

# Analysis frame and model constants:
# - Acoustic energy is computed in 20 ms steps (matching src/segmenter.py).
# - Silero VAD expects 16 kHz audio in fixed 512-sample (32 ms) chunks.
FRAME_SEC = 0.020  # 20 ms analysis frames (same as the segmenter's CUT_FRAME_SAMPLES at 16 kHz)
VAD_SR = 16000
VAD_WINDOW = 512   # Silero's window at 16 kHz (32 ms)
AUDIO_EXTS = (".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac", ".opus", ".wma", ".webm")


@dataclass(frozen=True)
class CutSettings:
    """All scoring knobs in one place.

    Note on dBFS (decibels relative to full scale):
    0 dBFS is the loudest possible digital signal (amplitude 1.0); quieter
    sounds are negative numbers (e.g., -20 dBFS is speech, -60 dBFS is quiet).
    """

    # --- acoustic level ---
    pause_depth_db: float = 15.0      # absolute: edge this far below speech is "clean"
    full_risk_db: float = 5.0         # absolute: edge this close to speech -> risk 1.0
    clean_rel: float = 0.75           # relative: 75% of the way down from speech to noise -> "clean"
    full_rel: float = 0.35            # relative: only 35% of the way down -> risk 1.0
    noise_percentile: float = 10.0    # 10th percentile of 20 ms frame energies estimates background noise
    speech_percentile: float = 75.0   # 75th percentile estimates typical speech loudness
    max_dynamic_db: float = 40.0      # cap speech-noise range (digital silence would inflate it)
    min_dynamic_db: float = 12.0      # below this contrast, acoustics alone cannot tell speech from noise
    min_speech_db: float = -50.0      # below this the whole clip is basically silence
    edge_frames: int = 1              # outermost 20 ms frame(s) to inspect at start and end

    # --- acoustic confirmers (only raise risk when level is already suspicious) ---
    trend_frames: int = 5             # compare edge frame against the next 5 frames inward (100 ms)
    trend_weight: float = 0.30        # how much a non-decaying energy slope adds to acoustic risk
    click_weight: float = 0.20        # how much a hard-cut sample jump at the edge adds to acoustic risk
    click_clean_db: float = -20.0     # mean |edge samples| this far below speech rms -> no click
    click_full_db: float = -6.0       # ... this close to speech rms -> click risk 1.0
    click_sec: float = 0.0005         # edge sample window for the click check (0.5 ms)

    # --- silero vad ---
    vad_edge_windows: int = 2         # inspect the outermost 2 x 32 ms windows (64 ms) at each edge
    vad_clean_prob: float = 0.30      # Silero speech probability <= 0.30 -> VAD risk 0
    vad_speech_prob: float = 0.80     # Silero speech probability >= 0.80 -> VAD risk 1

    # --- whisper ---
    whisper_gap_sec: float = 0.08     # word closer than this to the edge is suspicious
                                      # (Whisper timestamps are only good to ~50-100 ms)

    # --- blend weights; renormalised over whichever signals are available ---
    w_acoustic: float = 0.4
    w_vad: float = 0.4
    w_whisper: float = 0.2

    # --- verdicts ---
    flag_risk: float = 0.50           # combined risk >= 0.50 -> FLAG (likely cut mid-word)
    review_risk: float = 0.25         # 0.25 <= risk < 0.50 -> REVIEW (needs human check)
    low_contrast_conf: float = 0.50   # acoustic-only + confidence below this -> at least REVIEW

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
        # dtype="float32" automatically scales integer PCM (e.g., 16-bit) into [-1.0, 1.0].
        audio, sr = sf.read(str(path), dtype="float32")
    except Exception:
        # Formats like MP3/M4A/AAC/WMA may not be supported by libsndfile, so decode via ffmpeg.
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
        # Collapse stereo / multi-channel audio down to mono by averaging channels.
        audio = audio.mean(axis=1)
    # Return a contiguous C-order float32 array so slicing/reshaping and torch/scipy stay fast.
    return np.ascontiguousarray(audio, dtype=np.float32), int(sr)


def frame_energy_db(audio: np.ndarray, frame: int) -> np.ndarray:
    """RMS energy in dBFS for non-overlapping frames (same formula as src/classifier.py)."""
    n = len(audio) // frame
    if n == 0:
        return np.empty(0, dtype=np.float32)
    # Reshape 1D audio into (num_frames, samples_per_frame), dropping any partial trailing samples.
    frames = audio[: n * frame].reshape(n, frame)
    # Root Mean Square (RMS) measures average signal power per frame.
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    # Clamp at 1e-10 (-200 dBFS) so pure digital silence never produces log10(0) = -inf.
    return (20.0 * np.log10(np.maximum(rms, 1e-10))).astype(np.float32)


def edge_db(audio: np.ndarray, frame: int, side: str, edge_frames: int = 2) -> float:
    """Mean energy (dBFS) of the outermost `edge_frames` frames at the start or end."""
    n = frame * edge_frames
    chunk = audio[:n] if side == "start" else audio[-n:]
    rms = float(np.sqrt(np.mean(chunk ** 2)))
    return 20.0 * np.log10(max(rms, 1e-10))


def edge_abs_mean(audio: np.ndarray, n: int, side: str) -> float:
    """Mean absolute amplitude of the outermost `n` samples (used to detect abrupt edge clicks)."""
    chunk = audio[:n] if side == "start" else audio[-n:]
    return float(np.mean(np.abs(chunk)))


# --------------------------------------------------------------------------- #
# Optional Silero VAD (edge speech probability)
# --------------------------------------------------------------------------- #
def _to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """Resample any sample rate to 16 kHz (required by Silero VAD)."""
    if sr == VAD_SR:
        return np.ascontiguousarray(audio, dtype=np.float32)
    try:
        # Polyphase resampling gives clean anti-aliased conversion using reduced integer ratios.
        from scipy.signal import resample_poly
        g = math.gcd(sr, VAD_SR)
        out = resample_poly(audio, VAD_SR // g, sr // g)
    except ImportError:
        # Lightweight linear-interpolation fallback if scipy is not installed.
        n_out = max(1, int(round(len(audio) * VAD_SR / sr)))
        out = np.interp(np.linspace(0, len(audio) - 1, n_out), np.arange(len(audio)), audio)
    return np.ascontiguousarray(out, dtype=np.float32)


class EdgeVAD:
    """Silero VAD wrapper that returns the speech probability at each clip edge.

    Pass `model=` to reuse a Silero model you already loaded elsewhere in the
    project (avoids loading it twice). torch is imported lazily.
    """

    def __init__(self, model: Any = None, edge_windows: int = DEFAULT_SETTINGS.vad_edge_windows):
        import torch  # lazy: keeps the module light when VAD isn't used
        self._torch = torch
        self.edge_windows = max(1, int(edge_windows))
        if model is None:
            try:
                from silero_vad import load_silero_vad
                model = load_silero_vad()
            except ImportError:
                model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)
        self.model = model

    def _probs(self, x16: np.ndarray) -> List[float]:
        """Run the model over consecutive 512-sample windows (state reset first)."""
        torch = self._torch
        # Silero VAD is a recurrent model that carries hidden state between chunks;
        # always reset it so previous clips/passes do not leak into this run.
        if hasattr(self.model, "reset_states"):
            self.model.reset_states()
        probs: List[float] = []
        with torch.no_grad():
            for i in range(len(x16) // VAD_WINDOW):
                chunk = torch.from_numpy(x16[i * VAD_WINDOW:(i + 1) * VAD_WINDOW].copy())
                probs.append(float(self.model(chunk, VAD_SR).item()))
        return probs

    def edge_probs(self, audio: np.ndarray, sr: int) -> Optional[Tuple[float, float]]:
        """(start_prob, end_prob), or None if the clip is too short for the VAD.

        Two passes so no edge window is zero-padded: one aligned to the start
        (drops the tail remainder) and one aligned to the end (drops the head
        remainder).
        """
        x = _to_16k(audio, sr)
        k = self.edge_windows
        if len(x) < VAD_WINDOW * (k + 1):
            return None
        rem = len(x) % VAD_WINDOW
        # Pass 1: align windows to sample 0 (start edge is exact).
        start_probs = self._probs(x[: len(x) - rem] if rem else x)
        # Pass 2: if length isn't a multiple of 512, shift by `rem` so the final window hits the exact end.
        end_probs = start_probs if rem == 0 else self._probs(x[rem:])
        # Take the peak speech probability across the outermost `k` windows at each edge.
        return max(start_probs[:k]), max(end_probs[-k:])

    def release(self) -> None:
        """Drop the model so GPU/CPU memory can be reclaimed by the caller."""
        self.model = None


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
        """Transcribe `path` and return sorted word dicts: {text, start, end, prob}."""
        out: List[Dict[str, Any]] = []
        if self.backend == "faster-whisper":
            # Keep vad_filter=False so Whisper does not skip speech right at the clip boundaries.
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
# Scoring (every sub-score returns a float in 0.0 .. 1.0)
# --------------------------------------------------------------------------- #
def _clip01(x: float) -> float:
    """Clamp any numeric score into the [0.0, 1.0] range."""
    return float(np.clip(x, 0.0, 1.0))


def level_risk(depth_db: float, rel_depth: float, cfg: CutSettings = DEFAULT_SETTINGS) -> float:
    """Edge loudness risk. Quiet by EITHER the absolute or the relative yardstick -> low risk.

    - `depth_db`: how many dB quieter the edge is than the clip's speech level.
    - `rel_depth`: fraction of the way from speech (0.0) down to noise floor (1.0).
    Taking `min(abs_risk, rel_risk)` protects noisy/music clips whose pauses
    never drop a full 15 dB, as long as the edge is near that clip's own floor.
    """
    abs_span = max(cfg.pause_depth_db - cfg.full_risk_db, 1e-6)
    rel_span = max(cfg.clean_rel - cfg.full_rel, 1e-6)
    abs_risk = _clip01((cfg.pause_depth_db - depth_db) / abs_span)
    rel_risk = _clip01((cfg.clean_rel - rel_depth) / rel_span)
    return min(abs_risk, rel_risk)


def trend_risk(edge_frame_db: float, inner_mean_db: float, level: float) -> float:
    """High when energy is NOT falling toward the edge. Gated by the level risk.

    In a natural pause, energy decays into the edge (`change <= -6 dB` -> 0 risk).
    If energy is flat or rising into the boundary (`change >= 0 dB` -> 1.0), it
    looks like an abrupt cut. Multiplying by `level` ensures a quiet edge never
    gets penalized by trend.
    """
    change = edge_frame_db - inner_mean_db          # <= -6 dB: clearly decaying into the edge
    return _clip01((change + 6.0) / 6.0) * level


def click_risk(edge_abs: float, speech_rms: float, level: float,
               cfg: CutSettings = DEFAULT_SETTINGS) -> Tuple[float, float]:
    """(click_db, risk). Speech-sized samples at the very edge suggest a hard cut.

    Measures the outermost 0.5 ms of samples against the clip's speech RMS.
    Gated by `level` so it only confirms suspicion on an already-loud edge.
    """
    click_db = 20.0 * np.log10(max(edge_abs, 1e-10) / max(speech_rms, 1e-10))
    span = max(cfg.click_full_db - cfg.click_clean_db, 1e-6)
    return float(click_db), _clip01((click_db - cfg.click_clean_db) / span) * level


def vad_risk(prob: float, cfg: CutSettings = DEFAULT_SETTINGS) -> float:
    """Map Silero's speech probability [0..1] to risk [0..1] between clean/speech thresholds."""
    span = max(cfg.vad_speech_prob - cfg.vad_clean_prob, 1e-6)
    return _clip01((prob - cfg.vad_clean_prob) / span)


def whisper_risk(
    word: Dict[str, Any], side: str, duration: float, cfg: CutSettings = DEFAULT_SETTINGS
) -> Tuple[float, float]:
    """Return (gap_sec between word and clip edge, whisper risk 0..1).

    Closer words score higher proximity; low Whisper word probability (`prob`)
    increases the penalty from 0.6x (prob=1.0) up to 1.0x (prob=0.0).
    """
    gap = word["start"] if side == "start" else duration - word["end"]
    proximity = float(np.clip(1.0 - max(gap, 0.0) / max(cfg.whisper_gap_sec, 1e-6), 0.0, 1.0))
    prob = float(np.clip(word.get("prob", 1.0), 0.0, 1.0))
    return float(gap), proximity * (0.6 + 0.4 * (1.0 - prob))


def verdict_for(risk: float, cfg: CutSettings = DEFAULT_SETTINGS) -> str:
    """Convert a numeric risk score [0..1] into OK / REVIEW / FLAG."""
    if risk >= cfg.flag_risk:
        return "FLAG"
    if risk >= cfg.review_risk:
        return "REVIEW"
    return "OK"


_EMPTY_FIELDS = (
    "risk", "start_risk", "end_risk",
    "start_acoustic_risk", "end_acoustic_risk",
    "start_vad_prob", "end_vad_prob", "start_vad_risk", "end_vad_risk",
    "start_whisper_risk", "end_whisper_risk",
    "start_depth_db", "end_depth_db", "start_rel_depth", "end_rel_depth",
    "start_trend_db", "end_trend_db", "start_click_db", "end_click_db",
    "start_word_gap_sec", "end_word_gap_sec",
    "speech_level_db", "noise_floor_db", "contrast_db", "acoustic_confidence",
)


def analyse_audio(
    audio: np.ndarray,
    sr: int,
    name: str = "clip",
    words: Optional[List[Dict[str, Any]]] = None,
    cfg: CutSettings = DEFAULT_SETTINGS,
    notes: Optional[List[str]] = None,
    vad: Optional[EdgeVAD] = None,
    vad_probs: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Score both edges of one clip. `words` are Whisper words relative to the clip start.

    `vad` is an optional EdgeVAD (or pass precomputed `vad_probs` as `(start_prob, end_prob)`
    to avoid re-running Silero when re-scoring). Keys starting with "_" are private (large /
    not for reports): use `public()`.
    """
    # Step 1: Center the waveform around 0 so any hardware DC bias doesn't inflate RMS/click checks.
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size:
        audio = audio - np.float32(audio.mean())          # remove DC offset
    duration = len(audio) / sr
    frame = max(1, int(round(FRAME_SEC * sr)))
    reasons: List[str] = list(notes or [])
    rec: Dict[str, Any] = {k: None for k in _EMPTY_FIELDS}
    rec.update(file=name, duration_sec=round(duration, 3), used_whisper=False, used_vad=False,
               low_contrast=False, first_word=None, last_word=None, flagged_sides=[],
               _words=words or [])

    # Step 2: Slice the clip into 20 ms energy frames.
    # Compute a start-aligned array AND an end-aligned array so the end edge check
    # always inspects the exact final 20 ms even if clip length isn't a multiple of `frame`.
    min_frames = max(10, cfg.trend_frames + 2)
    energies = frame_energy_db(audio, frame)                       # aligned to clip start
    if len(energies) < min_frames:
        rec.update(verdict="REVIEW", reasons=reasons + ["clip too short to analyse"])
        return rec
    energies_end = frame_energy_db(audio[len(audio) % frame:], frame)  # aligned to clip end

    # Step 3: Estimate this clip's own speech loudness (75th percentile) and bail out if silent.
    speech_db = float(np.percentile(energies, cfg.speech_percentile))
    rec["speech_level_db"] = round(speech_db, 1)
    if speech_db < cfg.min_speech_db:
        rec.update(verdict="REVIEW", reasons=reasons + ["clip is (almost) silent - no speech found"])
        return rec

    # Step 4: Estimate background noise floor and dynamic range (speech vs noise contrast).
    # Capping noise floor at `max_dynamic_db` below speech prevents digital-silence padding
    # from stretching the range. `ac_conf` shrinks acoustic weight on flat/noisy clips.
    noise_raw = float(np.percentile(energies, cfg.noise_percentile))
    contrast_db = speech_db - noise_raw
    noise_db = max(noise_raw, speech_db - cfg.max_dynamic_db)
    dyn = max(speech_db - noise_db, 1.0)
    ac_conf = _clip01(contrast_db / max(cfg.min_dynamic_db, 1e-6))
    rec.update(noise_floor_db=round(noise_db, 1), contrast_db=round(contrast_db, 1),
               acoustic_confidence=round(ac_conf, 2))
    speech_rms = 10.0 ** (speech_db / 20.0)
    click_n = max(4, int(round(cfg.click_sec * sr)))

    # Step 5: Gather optional Whisper and Silero VAD edge evidence.
    have_whisper = bool(words)
    rec["used_whisper"] = have_whisper
    if have_whisper:
        rec["first_word"], rec["last_word"] = words[0]["text"], words[-1]["text"]

    if vad_probs is None and vad is not None:
        try:
            vad_probs = vad.edge_probs(audio, sr)
            if vad_probs is None:
                reasons.append("clip too short for VAD edge check")
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"vad failed: {exc} (continuing without it)")
    rec["used_vad"] = vad_probs is not None

    # Step 6: Score the "start" and "end" edges independently.
    edge_risks: Dict[str, float] = {}
    for side in ("start", "end"):
        # ---- acoustic: level + trend + click ----
        e_db = edge_db(audio, frame, side, cfg.edge_frames)
        depth = speech_db - e_db          # positive = quieter than speech
        rel = depth / dyn                 # ~0 near speech, ~1 near noise floor
        lvl = level_risk(depth, rel, cfg)

        # Compare the outermost 20 ms frame to the 100 ms (`trend_frames`) just inside it.
        if side == "start":
            edge_frame, inner = float(energies[0]), energies[1:1 + cfg.trend_frames]
        else:
            edge_frame, inner = float(energies_end[-1]), energies_end[-1 - cfg.trend_frames:-1]
        trend_db = edge_frame - float(np.mean(inner))
        t_risk = trend_risk(edge_frame, float(np.mean(inner)), lvl)
        c_db, c_risk = click_risk(edge_abs_mean(audio, click_n, side), speech_rms, lvl, cfg)

        a_risk = _clip01(lvl + cfg.trend_weight * t_risk + cfg.click_weight * c_risk)

        # ---- vad ----
        v_prob = v_risk = None
        if vad_probs is not None:
            v_prob = vad_probs[0] if side == "start" else vad_probs[1]
            v_risk = vad_risk(v_prob, cfg)

        # ---- whisper ----
        w_risk = None
        word = None
        if have_whisper:
            word = words[0] if side == "start" else words[-1]
            gap, w_risk = whisper_risk(word, side, duration, cfg)
            rec[f"{side}_word_gap_sec"] = round(gap, 3)
            rec[f"{side}_word_prob"] = round(float(word.get("prob", 1.0)), 2)

        # ---- blend: weighted average over whichever signals exist ----
        # Acoustic weight is scaled by `ac_conf` so noisy/low-contrast clips defer to VAD/Whisper.
        parts_w: List[Tuple[float, float]] = [(cfg.w_acoustic * ac_conf, a_risk)]
        if v_risk is not None:
            parts_w.append((cfg.w_vad, v_risk))
        if w_risk is not None:
            parts_w.append((cfg.w_whisper, w_risk))
        total_w = sum(w for w, _ in parts_w)
        if total_w <= 1e-9:                      # zero-contrast clip and nothing else to go on
            risk = a_risk
        else:
            risk = sum(w * r for w, r in parts_w) / total_w

        edge_risks[side] = risk
        rec[f"{side}_edge_db"] = round(e_db, 1)
        rec[f"{side}_depth_db"] = round(depth, 1)
        rec[f"{side}_rel_depth"] = round(rel, 2)
        rec[f"{side}_trend_db"] = round(trend_db, 1)
        rec[f"{side}_click_db"] = round(c_db, 1)
        rec[f"{side}_acoustic_risk"] = round(a_risk, 2)
        rec[f"{side}_vad_prob"] = None if v_prob is None else round(v_prob, 2)
        rec[f"{side}_vad_risk"] = None if v_risk is None else round(v_risk, 2)
        rec[f"{side}_whisper_risk"] = None if w_risk is None else round(w_risk, 2)
        rec[f"{side}_risk"] = round(risk, 2)

        if risk >= cfg.review_risk:
            bits = [f"acoustic: edge {depth:.1f} dB below speech, trend {trend_db:+.1f} dB "
                    f"(risk {a_risk:.2f})"]
            if v_risk is not None:
                bits.append(f"vad: speech p={v_prob:.2f} (risk {v_risk:.2f})")
            if w_risk is not None:
                bits.append(
                    f"whisper: '{word['text']}' {rec[f'{side}_word_gap_sec']:.2f}s from edge, "
                    f"p={float(word.get('prob', 1.0)):.2f} (risk {w_risk:.2f})")
            reasons.append(f"{side} edge risk {risk:.2f} -> " + "; ".join(bits))

    worst = max(edge_risks.values())

    # Acoustics alone on a flat, low-contrast clip can't separate pauses from speech.
    # Don't call it clean: send it to a human.
    if ac_conf < cfg.low_contrast_conf and vad_probs is None and not have_whisper:
        rec["low_contrast"] = True
        reasons.append(f"low loudness contrast ({contrast_db:.1f} dB speech vs noise); "
                       f"acoustic evidence is weak - enable VAD/Whisper or review manually")
        worst = max(worst, cfg.review_risk)

    rec["risk"] = round(worst, 2)
    rec["flagged_sides"] = [s for s, r in edge_risks.items() if r >= cfg.flag_risk]
    rec["verdict"] = verdict_for(worst, cfg)
    rec["reasons"] = reasons
    return rec


def check_file(
    path: Path,
    timer: Optional[WordTimer] = None,
    cfg: CutSettings = DEFAULT_SETTINGS,
    vad: Optional[EdgeVAD] = None,
) -> Dict[str, Any]:
    """Load one file, optionally get Whisper words, and score it."""
    path = Path(path)
    audio, sr = load_audio(path)
    words, notes = None, []
    if timer is not None:
        try:
            words = timer.words(path)
        except Exception as exc:  # noqa: BLE001
            notes.append(f"whisper failed: {exc} (continuing without it)")
    return analyse_audio(audio, sr, str(path), words, cfg, notes, vad)


def collect_files(inputs: Iterable[Union[str, Path]]) -> List[Path]:
    files: List[Path] = []
    seen: set[str] = set()
    for item in inputs:
        p = Path(str(item).strip().strip('"').strip("'")).expanduser()
        if p.is_dir():
            candidates = sorted(
                f for f in p.rglob("*")
                if f.is_file() and f.suffix.lower() in AUDIO_EXTS
            )
        elif p.is_file():
            candidates = [p]
        else:
            candidates = []
        for f in candidates:
            key = str(f.resolve())
            if key not in seen:
                seen.add(key)
                files.append(f)
    return files


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
CSV_COLUMNS = [
    "file", "verdict", "flagged_sides", "risk", "duration_sec", "speech_level_db", "noise_floor_db",
    "contrast_db", "acoustic_confidence", "low_contrast", "used_vad", "used_whisper",
    "start_risk", "start_acoustic_risk", "start_vad_risk", "start_whisper_risk",
    "start_depth_db", "start_rel_depth", "start_trend_db", "start_click_db",
    "start_vad_prob", "start_word_gap_sec",
    "end_risk", "end_acoustic_risk", "end_vad_risk", "end_whisper_risk",
    "end_depth_db", "end_rel_depth", "end_trend_db", "end_click_db",
    "end_vad_prob", "end_word_gap_sec",
    "first_word", "last_word", "reasons",
]


_CSV_BOOL_FIELDS = {"low_contrast", "used_vad", "used_whisper"}
_CSV_STR_FIELDS = {"file", "verdict", "flagged_sides", "first_word", "last_word", "reasons"}


def public(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Strip private (underscore) keys so a record is safe to write to JSON/CSV."""
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def record_to_csv_row(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Convert an analysis record into a flat dict matching `CSV_COLUMNS`."""
    row = public(rec)
    row["flagged_sides"] = ",".join(row.get("flagged_sides") or [])
    row["reasons"] = " | ".join(row.get("reasons") or [])
    return row


def to_json_bytes(records: List[Dict[str, Any]]) -> bytes:
    """Serialize analysis records to UTF-8 JSON (excluding private `_` keys)."""
    return json.dumps([public(r) for r in records], ensure_ascii=False, indent=2).encode("utf-8")


def to_csv_bytes(records: List[Dict[str, Any]]) -> bytes:
    """Serialize analysis records to UTF-8-with-BOM CSV (so Excel renders Arabic cleanly)."""
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for rec in records:
        writer.writerow(record_to_csv_row(rec))
    return buf.getvalue().encode("utf-8-sig")


def append_csv_record(csv_path: Union[str, Path], rec: Dict[str, Any]) -> None:
    """Append one analysis record to `csv_path` and flush immediately to disk."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    has_content = path.exists() and path.stat().st_size > 0
    mode = "a" if has_content else "w"
    encoding = "utf-8" if has_content else "utf-8-sig"
    with open(path, mode, encoding=encoding, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        if not has_content:
            writer.writeheader()
        writer.writerow(record_to_csv_row(rec))
        handle.flush()
        os.fsync(handle.fileno())


def _parse_csv_bool(value: Optional[str]) -> Optional[bool]:
    if value is None or value == "":
        return None
    lowered = value.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    return None


def _parse_csv_float(value: Optional[str]) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def load_csv_records(csv_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load previously written progress records from `csv_path`, skipping incomplete rows."""
    path = Path(csv_path)
    if not path.is_file():
        return []
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            file_val = (raw_row.get("file") or "").strip()
            verdict_val = (raw_row.get("verdict") or "").strip()
            if not file_val or not verdict_val:
                continue
            rec: Dict[str, Any] = {"file": file_val, "verdict": verdict_val}
            flagged_raw = (raw_row.get("flagged_sides") or "").strip()
            rec["flagged_sides"] = [s.strip() for s in flagged_raw.split(",") if s.strip()]
            reasons_raw = (raw_row.get("reasons") or "").strip()
            rec["reasons"] = [r.strip() for r in reasons_raw.split(" | ") if r.strip()]
            for col in CSV_COLUMNS:
                if col in ("file", "verdict", "flagged_sides", "reasons"):
                    continue
                val = raw_row.get(col)
                if col in _CSV_BOOL_FIELDS:
                    rec[col] = _parse_csv_bool(val)
                elif col in _CSV_STR_FIELDS:
                    rec[col] = val if val not in (None, "") else None
                else:
                    rec[col] = _parse_csv_float(val)
            records.append(rec)
    return records


def progress_csv_path(
    inputs: Iterable[Union[str, Path]],
    fallback_dir: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Return a deterministic progress CSV path for the given local input path(s)."""
    cleaned = [str(item).strip().strip('"').strip("'") for item in inputs if str(item).strip()]
    if not cleaned:
        return None
    if len(cleaned) == 1:
        p = Path(cleaned[0]).expanduser()
        base_dir = p if p.is_dir() else p.parent
        return base_dir / "cut_checker_progress.csv"
    resolved = sorted(str(Path(item).expanduser().resolve()) for item in cleaned)
    digest = hashlib.sha1("\n".join(resolved).encode("utf-8")).hexdigest()[:12]
    target_dir = Path(fallback_dir) if fallback_dir is not None else Path(cleaned[0]).expanduser().parent
    return target_dir / f"cut_checker_progress_{digest}.csv"
