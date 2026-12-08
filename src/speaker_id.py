"""
src/speaker_id.py
=================
Optional stage: recognise WHO is speaking, across recordings (speaker identification).

Diarization (src/diarizer.py) separates the voices inside ONE recording and calls them SPEAKER_00,
SPEAKER_01 ...  Those labels mean nothing in the next recording.  This stage gives every person a
voiceprint, so the same person is recognised, and named, wherever they speak.

How it works
------------
1. A speaker-embedding model turns a few seconds of speech into a vector (a "voiceprint"): the same
   voice gives similar vectors, different voices give different ones.  Default model:
   speechbrain/spkrec-ecapa-voxceleb (Apache-2.0, free, local, ungated, mono 16 kHz).
2. ENROLL a person once: from a diarized recording (the clean stretches where only that speaker talks,
   overlapping speech is excluded) or from audio files of that person.  Voiceprints are stored in
   speakers/registry.json.
3. IDENTIFY a recording: every diarized speaker is compared (cosine similarity) with every enrolled
   person.  Result per speaker: "matched" (clear winner above the threshold), "uncertain" (a close
   second, or the best match is not consistent across the speaker's chunks), "unknown" (nobody scores
   high enough) or "too_little_speech".  With --apply, matched names are written to the speaker-names
   file; names you set by hand are never overwritten (unless --overwrite).

Commands (PowerShell, repository root; use the environment where speechbrain is installed):
    python src/speaker_id.py enroll --video-id ID --speaker SPEAKER_00 --name "Host"
    python src/speaker_id.py enroll --name "Guest" --audio guest1.mp3 guest2.wav
    python src/speaker_id.py identify --video-id ID --apply
    python src/speaker_id.py list
    python src/speaker_id.py calibrate            # how well do your enrolled voices separate? suggests a threshold
    python src/speaker_id.py remove --name "Guest"

Needs a finished diarization for the recording (python src/diarizer.py --video-id ID).

Privacy and honesty
-------------------
* A voiceprint is biometric data of a real person: enroll people only with their consent, keep
  speakers/registry.json out of version control and out of anything you publish, and consider
  publishing roles or pseudonyms instead of real names (export with --no-speaker-names).
* Matching is a probability, not a proof: always read the score and margin, and check "uncertain" and
  "unknown" speakers by listening.  The default threshold (0.50) is a starting value: run `calibrate`.
* The model was trained on VoxCeleb (mostly English, interview-style speech); its accuracy on Egyptian
  Arabic podcasts is not guaranteed.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

METADATA_DIR = PROJECT_ROOT / "metadata"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REGISTRY_PATH = PROJECT_ROOT / "speakers" / "registry.json"
MODEL_CACHE = PROJECT_ROOT / ".cache" / "speaker_model"

EMBEDDING_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
SAMPLE_RATE = 16_000

MIN_CHUNK_SEC = 2.0            # shorter stretches of clean speech are not used
MAX_CHUNK_SEC = 8.0            # longer ones are cut into pieces of at most this length
ENROLL_MAX_CHUNKS = 20
IDENTIFY_MAX_CHUNKS = 30
MIN_ENROLL_SEC = 15.0          # clean speech needed to enroll a person
MIN_ENROLL_CHUNKS = 3
DEFAULT_THRESHOLD = 0.50       # cosine similarity needed for a match (tune with `calibrate`)
DEFAULT_MARGIN = 0.05          # the winner must beat the runner-up by this much
MIN_VOTE_SHARE = 0.5           # share of a speaker's chunks that must agree with the overall winner
IDENTITIES_SUFFIX = "_speaker_identities.json"


def merge_intervals(intervals: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Merge overlapping or touching intervals."""
    merged: List[Tuple[float, float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        elif end > start:
            merged.append((start, end))
    return merged


def _turn_fields(turn: Dict[str, Any]) -> Tuple[float, float, str]:
    """Read diarization turns from either the pipeline or standalone diarizer format."""
    start = float(turn.get("start_sec", turn.get("start", 0.0)))
    end = float(turn.get("end_sec", turn.get("end", start)))
    speaker = turn.get("speaker_id", turn.get("speaker"))
    if speaker is None:
        raise ValueError("Diarization turn is missing speaker_id/speaker.")
    return start, end, str(speaker)


def _load_names(video_id: str, metadata_dir: Path) -> Dict[str, str]:
    path = Path(metadata_dir) / f"{video_id}_speaker_names.json"
    return _load_json(path) if path.exists() else {}


def _names_path(video_id: str, metadata_dir: Path) -> Path:
    return Path(metadata_dir) / f"{video_id}_speaker_names.json"


# --------------------------------------------------------------------------- #
# Intervals: which stretches of a recording are clean speech of one person
# --------------------------------------------------------------------------- #
def subtract_intervals(a: Sequence[Tuple[float, float]], b: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """The parts of the (merged, sorted) intervals a that are not covered by the (merged, sorted) intervals b."""
    out: List[Tuple[float, float]] = []
    for start, end in a:
        cursor = start
        for b_start, b_end in b:
            if b_end <= cursor:
                continue
            if b_start >= end:
                break
            if b_start > cursor:
                out.append((cursor, b_start))
            cursor = max(cursor, b_end)
            if cursor >= end:
                break
        if cursor < end:
            out.append((cursor, end))
    return out


def clean_intervals(turns: Sequence[Dict[str, Any]], label: str) -> List[Tuple[float, float]]:
    """Time during which ONLY this speaker talks."""
    normalized = [_turn_fields(turn) for turn in turns]
    own = merge_intervals((s, e) for s, e, speaker in normalized if speaker == label)
    others = merge_intervals((s, e) for s, e, speaker in normalized if speaker != label)
    return subtract_intervals(own, others)


def split_intervals(intervals: Sequence[Tuple[float, float]], min_len: float = MIN_CHUNK_SEC,
                    max_len: float = MAX_CHUNK_SEC) -> List[Tuple[float, float]]:
    """Drop stretches shorter than min_len and cut longer ones into equal pieces of at most max_len."""
    pieces: List[Tuple[float, float]] = []
    for start, end in intervals:
        length = end - start
        if length < min_len:
            continue
        n = math.ceil(length / max_len)
        step = length / n
        pieces += [(start + i * step, start + (i + 1) * step) for i in range(n)]
    return pieces


def pick_evenly(items: Sequence[Any], n: int) -> List[Any]:
    """n items spread evenly over the list (all of them if there are fewer), in their original order."""
    if len(items) <= n:
        return list(items)
    indices = sorted(set(np.linspace(0, len(items) - 1, n).round().astype(int).tolist()))
    return [items[i] for i in indices]


def speaker_chunks(turns: Sequence[Dict[str, Any]], label: str, max_chunks: int,
                   min_len: float = MIN_CHUNK_SEC, max_len: float = MAX_CHUNK_SEC) -> List[Tuple[float, float]]:
    """Clean speech of one diarized speaker, as chunks spread over the whole recording."""
    return pick_evenly(split_intervals(clean_intervals(turns, label), min_len, max_len), max_chunks)


# --------------------------------------------------------------------------- #
# Voiceprints
# --------------------------------------------------------------------------- #
def l2_normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(vector)
    return vector if norm == 0 else vector / norm


def centroid(embeddings: np.ndarray) -> np.ndarray:
    """The average voiceprint of several chunks (each normalized first), normalized again."""
    rows = np.array([l2_normalize(e) for e in np.atleast_2d(embeddings)])
    return l2_normalize(rows.mean(axis=0))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(l2_normalize(a), l2_normalize(b)))


class SpeechBrainEmbedder:
    """ECAPA-TDNN voiceprints from SpeechBrain.  Loaded when first used; all torch work is in embed()."""

    model_id = EMBEDDING_MODEL

    def __init__(self, device: str = "cuda", cache_dir: Path = MODEL_CACHE):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier

        use_cuda = device == "cuda" and torch.cuda.is_available()
        options: Dict[str, Any] = {"source": self.model_id, "savedir": str(cache_dir),
                                   "run_opts": {"device": "cuda" if use_cuda else "cpu"}}
        try:                                   # copy instead of symlink: symlinks need extra rights on Windows
            from speechbrain.utils.fetching import LocalStrategy
            options["local_strategy"] = LocalStrategy.COPY
        except ImportError:
            pass
        try:
            self._model = EncoderClassifier.from_hparams(**options)
        except TypeError:                      # older SpeechBrain without local_strategy
            options.pop("local_strategy", None)
            self._model = EncoderClassifier.from_hparams(**options)
        self._torch = torch
        self._device = "cuda" if use_cuda else "cpu"

    def embed(self, audio: np.ndarray) -> np.ndarray:
        """Voiceprint (normalized vector) of a mono 16 kHz float32 waveform."""
        signal = self._torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0).to(self._device)
        with self._torch.inference_mode():
            vector = self._model.encode_batch(signal).squeeze().float().cpu().numpy()
        return l2_normalize(vector)

    def close(self) -> None:
        self._model = None
        if self._device == "cuda":
            self._torch.cuda.empty_cache()


def make_embedder(device: str = "cuda") -> Any:
    """Factory used by the command line (replaced in tests)."""
    return SpeechBrainEmbedder(device)


def embed_intervals(audio: np.ndarray, intervals: Sequence[Tuple[float, float]], embedder: Any,
                    sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """One voiceprint per interval of the waveform."""
    return np.array([embedder.embed(audio[int(s * sample_rate):int(e * sample_rate)]) for s, e in intervals])


def load_audio_16k_mono(path: Path) -> np.ndarray:
    """Read any audio file as mono 16 kHz float32 (converting with FFmpeg when needed)."""
    path = Path(path)
    try:
        info = sf.info(str(path))
        if info.samplerate == SAMPLE_RATE and info.channels == 1:
            audio, _ = sf.read(str(path), dtype="float32")
            return audio
    except RuntimeError:
        pass                                   # not a format libsndfile reads: let FFmpeg convert it
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "converted.wav"
        result = subprocess.run(
            ["ffmpeg", "-y", "-nostdin", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
             "-sample_fmt", "s16", str(target)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace")
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg could not read {path.name}:\n{result.stderr[-300:]}")
        audio, _ = sf.read(str(target), dtype="float32")
        return audio


# --------------------------------------------------------------------------- #
# The registry of enrolled people
# --------------------------------------------------------------------------- #
def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_registry(path: Path = REGISTRY_PATH) -> Dict[str, Any]:
    path = Path(path)
    return _load_json(path) if path.exists() else {"version": 1, "model": None, "speakers": {}}


def save_registry(registry: Dict[str, Any], path: Path = REGISTRY_PATH) -> None:
    _write_json(Path(path), registry)


def add_enrollment(registry: Dict[str, Any], name: str, embeddings: np.ndarray, model_id: str,
                   source: Dict[str, Any]) -> None:
    """Add voiceprints of one person.  Voiceprints from different models cannot be mixed."""
    name = name.strip()
    if not name:
        raise ValueError("A name is required.")
    if registry.get("model") not in (None, model_id):
        raise ValueError(f"The registry was built with {registry['model']}; it cannot take voiceprints from {model_id}. "
                         "Use the same model, or start a new registry (--registry).")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    registry["model"] = model_id
    person = registry["speakers"].setdefault(name, {"created_utc": now, "embeddings": [], "sources": []})
    person["embeddings"] += [[round(float(x), 5) for x in e] for e in np.atleast_2d(embeddings)]
    person["sources"].append({**source, "chunks": len(np.atleast_2d(embeddings)), "added_utc": now})
    person["centroid"] = [round(float(x), 5) for x in centroid(np.array(person["embeddings"]))]


def remove_speaker(registry: Dict[str, Any], name: str) -> None:
    if name not in registry["speakers"]:
        raise KeyError(f"'{name}' is not enrolled. Enrolled: {', '.join(sorted(registry['speakers'])) or 'nobody'}")
    del registry["speakers"][name]
    if not registry["speakers"]:
        registry["model"] = None


# --------------------------------------------------------------------------- #
# Matching
# --------------------------------------------------------------------------- #
def match_speaker(query: np.ndarray, registry: Dict[str, Any], threshold: float = DEFAULT_THRESHOLD,
                  margin: float = DEFAULT_MARGIN) -> Dict[str, Any]:
    """Compare one voiceprint with every enrolled person."""
    scores = {name: cosine(query, np.array(p["centroid"])) for name, p in registry["speakers"].items()}
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    if not ranked:
        return {"status": "no_registry", "best": None, "score": None, "second": None, "second_score": None,
                "margin": None, "all_scores": {}}
    (best, score), second = ranked[0], (ranked[1] if len(ranked) > 1 else (None, None))
    gap = None if second[1] is None else score - second[1]
    if score < threshold:
        status = "unknown"
    elif gap is not None and gap < margin:
        status = "uncertain"
    else:
        status = "matched"
    return {"status": status, "best": best, "score": round(score, 4), "second": second[0],
            "second_score": None if second[1] is None else round(second[1], 4),
            "margin": None if gap is None else round(gap, 4),
            "all_scores": {n: round(s, 4) for n, s in ranked}}


def identify_label(embeddings: np.ndarray, registry: Dict[str, Any], threshold: float, margin: float) -> Dict[str, Any]:
    """Identify one diarized speaker from the voiceprints of its chunks."""
    result = match_speaker(centroid(embeddings), registry, threshold, margin)
    if result["best"] is None:
        return {**result, "vote_share": None}
    votes = [match_speaker(e, registry, threshold, 0.0) for e in embeddings]
    agree = sum(1 for v in votes if v["best"] == result["best"] and v["score"] >= threshold)
    result["vote_share"] = round(agree / len(votes), 3)
    if result["status"] == "matched" and result["vote_share"] < MIN_VOTE_SHARE:
        result["status"] = "uncertain"         # the average says yes, but the chunks disagree with each other
    return result


# --------------------------------------------------------------------------- #
# Enrolling and identifying
# --------------------------------------------------------------------------- #
def _recording(video_id: str, metadata_dir: Path, processed_dir: Path) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    cache = Path(metadata_dir) / f"{video_id}_diarization.json"
    if not cache.exists():
        raise FileNotFoundError(f"{cache} not found - run the diarization first: python src/diarizer.py --video-id {video_id}")
    wavs = sorted(Path(processed_dir).glob(f"*{video_id}*.wav"))
    if not wavs:
        raise FileNotFoundError(f"No processed WAV for '{video_id}' in {processed_dir}.")
    audio, rate = sf.read(str(wavs[0]), dtype="float32")
    if rate != SAMPLE_RATE or audio.ndim != 1:
        raise ValueError(f"{wavs[0].name} must be mono 16 kHz.")
    turns = _load_json(cache).get("turns", [])
    # Normalize the pipeline's speaker_id/start_sec/end_sec format for downstream consumers.
    normalized_turns = []
    for turn in turns:
        start, end, speaker = _turn_fields(turn)
        normalized_turns.append({"start": start, "end": end, "speaker": speaker})
    return normalized_turns, audio


def enroll_from_recording(video_id: str, label: str, name: str, embedder: Any,
                          registry_path: Path = REGISTRY_PATH, metadata_dir: Path = METADATA_DIR,
                          processed_dir: Path = PROCESSED_DIR) -> Dict[str, Any]:
    """Enroll a person from the clean speech of one diarized speaker."""
    turns, audio = _recording(video_id, metadata_dir, processed_dir)
    if label not in {t["speaker"] for t in turns}:
        raise ValueError(f"{label} is not a speaker of {video_id}: {', '.join(sorted({t['speaker'] for t in turns}))}")
    chunks = speaker_chunks(turns, label, ENROLL_MAX_CHUNKS)
    seconds = sum(e - s for s, e in chunks)
    if len(chunks) < MIN_ENROLL_CHUNKS or seconds < MIN_ENROLL_SEC:
        raise ValueError(f"Only {seconds:.0f} s of clean speech ({len(chunks)} chunks) for {label}; need at least "
                         f"{MIN_ENROLL_SEC:.0f} s in {MIN_ENROLL_CHUNKS}+ chunks. Enroll from audio files instead.")
    registry = load_registry(registry_path)
    add_enrollment(registry, name, embed_intervals(audio, chunks, embedder), embedder.model_id,
                   {"video_id": video_id, "speaker": label})
    save_registry(registry, registry_path)
    return {"name": name, "chunks": len(chunks), "seconds": round(seconds, 1)}


def enroll_from_audio(name: str, paths: Sequence[Path], embedder: Any, registry_path: Path = REGISTRY_PATH) -> Dict[str, Any]:
    """Enroll a person from audio files that contain ONLY that person speaking."""
    embeddings, seconds, used = [], 0.0, []
    for path in paths:
        audio = load_audio_16k_mono(Path(path))
        chunks = split_intervals([(0.0, len(audio) / SAMPLE_RATE)])
        if chunks:
            embeddings.append(embed_intervals(audio, pick_evenly(chunks, ENROLL_MAX_CHUNKS), embedder))
            seconds += sum(e - s for s, e in chunks)
            used.append(Path(path).name)
    if not embeddings or seconds < MIN_ENROLL_SEC:
        raise ValueError(f"Only {seconds:.0f} s of usable speech in the files; need at least {MIN_ENROLL_SEC:.0f} s.")
    registry = load_registry(registry_path)
    add_enrollment(registry, name, np.vstack(embeddings), embedder.model_id, {"audio_files": used})
    save_registry(registry, registry_path)
    return {"name": name, "chunks": int(sum(len(e) for e in embeddings)), "seconds": round(seconds, 1)}


def identify_video(
    video_id: str,
    embedder: Any,
    registry_path: Path = REGISTRY_PATH,
    metadata_dir: Path = METADATA_DIR,
    processed_dir: Path = PROCESSED_DIR,
    threshold: float = DEFAULT_THRESHOLD,
    margin: float = DEFAULT_MARGIN,
    apply: bool = False,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Identify every diarized speaker of a recording; optionally write the matched names."""
    registry = load_registry(registry_path)
    if not registry["speakers"]:
        raise ValueError("Nobody is enrolled yet: python src/speaker_id.py enroll ...")
    if registry["model"] != embedder.model_id:
        raise ValueError(f"The registry uses {registry['model']} but the embedder is {embedder.model_id}.")
    turns, audio = _recording(video_id, metadata_dir, processed_dir)

    labels: Dict[str, Any] = {}
    for label in sorted({t["speaker"] for t in turns}):
        chunks = speaker_chunks(turns, label, IDENTIFY_MAX_CHUNKS)
        if not chunks:
            labels[label] = {"status": "too_little_speech", "best": None, "score": None, "chunks": 0, "seconds": 0.0}
            continue
        result = identify_label(embed_intervals(audio, chunks, embedder), registry, threshold, margin)
        labels[label] = {**result, "chunks": len(chunks), "seconds": round(sum(e - s for s, e in chunks), 1)}

    applied: Dict[str, str] = {}
    if apply:
        names = _load_names(video_id, metadata_dir)
        for label, res in labels.items():
            if res["status"] == "matched" and (overwrite or label not in names):
                names[label] = res["best"]
                applied[label] = res["best"]
        if applied:
            _write_json(_names_path(video_id, metadata_dir), names)

    report = {"video_id": video_id, "registry_model": registry["model"], "threshold": threshold, "margin": margin,
              "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "labels": labels, "applied_names": applied}
    _write_json(Path(metadata_dir) / f"{video_id}{IDENTITIES_SUFFIX}", report)
    return report


# --------------------------------------------------------------------------- #
# Calibration: how well do the enrolled voices separate?
# --------------------------------------------------------------------------- #
def calibrate(registry: Dict[str, Any], bag_size: int = 5, seed: int = 0) -> Dict[str, Any]:
    """Genuine vs impostor similarity of bags of chunks, and the threshold where both error rates meet.

    A bag of a person's chunks is compared with (a) the average of that person's OTHER chunks (genuine) and
    (b) every other person's average (impostor).  Bags mimic what identification does (it averages many chunks).
    """
    people = {n: np.array(p["embeddings"]) for n, p in registry["speakers"].items() if len(p["embeddings"]) >= 4}
    if len(people) < 2:
        raise ValueError("Calibration needs at least two enrolled people with 4+ chunks each.")
    rng = np.random.default_rng(seed)
    centroids = {n: centroid(e) for n, e in people.items()}
    genuine: List[float] = []
    impostor: List[float] = []
    for name, embs in people.items():
        order = rng.permutation(len(embs))
        size = max(1, min(bag_size, len(embs) // 2))
        for start in range(0, len(order) - size + 1, size):
            bag = order[start:start + size]
            rest = np.setdiff1d(order, bag)
            query = centroid(embs[bag])
            genuine.append(cosine(query, centroid(embs[rest])))
            impostor += [cosine(query, c) for other, c in centroids.items() if other != name]
    g, i = np.array(genuine), np.array(impostor)
    candidates = np.unique(np.concatenate([g, i]))
    best_t, best_gap = float(candidates[0]), 2.0
    for t in candidates:
        far, frr = float((i >= t).mean()), float((g < t).mean())
        if abs(far - frr) < best_gap:
            best_t, best_gap, eer = float(t), abs(far - frr), (far + frr) / 2
    safe = [float(t) for t in candidates if (i >= t).mean() == 0.0]
    return {"speakers": len(people), "genuine_scores": len(g), "impostor_scores": len(i),
            "genuine_mean": round(float(g.mean()), 4), "impostor_mean": round(float(i.mean()), 4),
            "genuine_min": round(float(g.min()), 4), "impostor_max": round(float(i.max()), 4),
            "equal_error_threshold": round(best_t, 4), "equal_error_rate": round(eer, 4),
            "threshold_with_no_false_match": None if not safe else round(min(safe), 4)}


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def _print_identities(report: Dict[str, Any]) -> None:
    print(f"\n[speaker_id] {report['video_id']} (threshold {report['threshold']}, margin {report['margin']})")
    for label, r in report["labels"].items():
        if r["best"] is None:
            print(f"  {label}: {r['status']}")
            continue
        runner = f", runner-up {r['second']} {r['second_score']}" if r.get("second") else ""
        print(f"  {label}: {r['status'].upper():<9} best {r['best']} (score {r['score']}{runner}; "
              f"{r['chunks']} chunks, {r['seconds']} s, {int(100 * (r['vote_share'] or 0))}% of chunks agree)")
    if report["applied_names"]:
        print("  names written: " + ", ".join(f"{k} = {v}" for k, v in report["applied_names"].items()))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Speaker identification: recognise who is speaking across recordings.")
    parser.add_argument("--registry", default=str(REGISTRY_PATH), help="voiceprint file (default: speakers/registry.json)")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    sub = parser.add_subparsers(dest="command", required=True)

    enroll = sub.add_parser("enroll", help="add a person's voiceprint")
    enroll.add_argument("--name", required=True)
    enroll.add_argument("--video-id", help="enroll from a diarized recording ...")
    enroll.add_argument("--speaker", help="... using this speaker label, e.g. SPEAKER_00")
    enroll.add_argument("--audio", nargs="+", help="... or from audio files with only this person speaking")

    ident = sub.add_parser("identify", help="recognise the speakers of a recording")
    ident.add_argument("--video-id", action="append", required=True)
    ident.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ident.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    ident.add_argument("--apply", action="store_true", help="write matched names to the speaker-names file")
    ident.add_argument("--overwrite", action="store_true", help="with --apply: also replace names you set by hand")

    sub.add_parser("list", help="show enrolled people")
    rem = sub.add_parser("remove", help="delete a person's voiceprint")
    rem.add_argument("--name", required=True)
    sub.add_parser("calibrate", help="measure how well the enrolled voices separate; suggest a threshold")
    args = parser.parse_args(argv)
    registry_path = Path(args.registry)

    try:
        if args.command == "list":
            registry = load_registry(registry_path)
            print(f"[speaker_id] model: {registry['model'] or '-'}; {len(registry['speakers'])} enrolled")
            for name, p in sorted(registry["speakers"].items()):
                print(f"  {name}: {len(p['embeddings'])} chunks from {len(p['sources'])} enrollment(s)")
            return 0
        if args.command == "remove":
            registry = load_registry(registry_path)
            remove_speaker(registry, args.name)
            save_registry(registry, registry_path)
            print(f"[speaker_id] removed {args.name}")
            return 0
        if args.command == "calibrate":
            report = calibrate(load_registry(registry_path))
            print("[speaker_id] calibration on your enrolled voices:")
            for key, value in report.items():
                print(f"  {key}: {value}")
            print(f"  -> try --threshold {report['equal_error_threshold']} (equal error rate {report['equal_error_rate']}); "
                  "a higher value is safer against wrong names")
            return 0

        embedder = make_embedder(args.device)
        try:
            if args.command == "enroll":
                if args.audio:
                    info = enroll_from_audio(args.name, [Path(p) for p in args.audio], embedder, registry_path)
                elif args.video_id and args.speaker:
                    info = enroll_from_recording(args.video_id, args.speaker, args.name, embedder, registry_path,
                                                 metadata_dir=METADATA_DIR, processed_dir=PROCESSED_DIR)
                else:
                    print("[speaker_id] give either --audio FILES or --video-id and --speaker")
                    return 1
                print(f"[speaker_id] enrolled {info['name']}: {info['chunks']} chunks, {info['seconds']} s of speech")
            else:
                for video_id in args.video_id:
                    _print_identities(identify_video(video_id, embedder, registry_path, metadata_dir=METADATA_DIR,
                                                     processed_dir=PROCESSED_DIR, threshold=args.threshold,
                                                     margin=args.margin, apply=args.apply, overwrite=args.overwrite))
        finally:
            if hasattr(embedder, "close"):
                embedder.close()
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as exc:
        print(f"[speaker_id] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
