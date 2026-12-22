
"""
src/pipeline.py
===============
End-to-End Arabic Speech Corpus Pipeline

Stages:
-------
Stage 1: Ingestion & Metadata
Stage 2: Audio Extraction & Validation
Stage 3: Waveform & Spectrogram Visualization
Stage 4: 4-Class Region Classification
Stage 5: Pause/Whisper-word-boundary Speech Segmentation
Stage 6: Signal-to-Noise Ratio per clip
Stage 7: ASR Transcription (Whisper + Cohere)
Stage 8: Arabic Transcript Normalization
Stage 9: ASR Evaluation and Human-Review Triage

Usage:
------
python src/pipeline.py
python src/pipeline.py "https://www.youtube.com/watch?v=..."
python src/pipeline.py "C:\\audio\\talk.mp3"
python src/pipeline.py "C:\\audio\\talk.mp3" --no-transcribe
python src/pipeline.py "C:\\audio\\talk.mp3" --max-segments 3
"""

import argparse
import hashlib
import json
import re
import shutil
import sys

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

METADATA_DIR = PROJECT_ROOT / "metadata"


# ============================================================
# 2. IMPORT PROJECT MODULES
# ============================================================

from src.audio_extractor import extract_audio, validate_audio
from src.ingest import ingest_video
from src.local_ingest import ALLOWED_EXTENSIONS, ingest_local_file

from src.visualizer import (
    plot_waveform_and_spectrogram,
    plot_full_audio_envelope,
)

from src.classifier import classify_audio
from src.segmenter import SEGMENTS_DIR, export_segments

from src.snr_estimator import (
    compute_snr_for_video,
    save_snr_records,
)

from src import transcriber
from src import normalizer
from src import evaluator
from src import voter


# ============================================================
# 3. DEFAULT NOTES
# ============================================================

DEFAULT_NOTES_URL = (
    "Downloaded for Arabic labelled speech corpus research."
)

DEFAULT_NOTES_FILE = (
    "Local file provided for Arabic labelled speech corpus research."
)


# ============================================================
# 4. GENERAL HELPERS
# ============================================================

def _banner(text: str) -> None:
    """Print a section heading."""

    print("\n" + "=" * 65)
    print(text)
    print("=" * 65)


def _looks_like_url(text: str) -> bool:
    """Check whether the input looks like a URL."""

    text = text.strip().lower()

    return (
        bool(re.match(r"^[a-z][a-z0-9+.-]*://", text))
        or text.startswith(
            (
                "www.",
                "youtu.be/",
                "youtube.com/",
                "m.youtube.com/",
            )
        )
    )


def resolve_source(
    text: str,
) -> Tuple[str, Union[str, Path]]:
    """
    Determine whether the user supplied a URL or local file.

    Returns:
        ("url", URL string)
        ("file", Path object)
    """

    raw = (text or "").strip()

    if not raw:
        raise ValueError("Nothing entered.")

    if _looks_like_url(raw):
        return "url", raw

    candidate = Path(
        raw.strip('"').strip("'")
    ).expanduser()

    if candidate.is_file():
        return "file", candidate

    raise ValueError(
        f"'{raw}' is neither a link nor an existing file. "
        "For a file, provide its full path."
    )


# ============================================================
# 5. ARCHIVE OLD OUTPUTS
# ============================================================

def _archive_stale_outputs(
    video_id: str,
    metadata_dir: Path = METADATA_DIR,
) -> list:
    """
    Archive old SNR, transcript, and review outputs.

    Stage 5 may recreate and renumber audio clips.

    Therefore, old transcripts and SNR measurements must
    not accidentally be attached to newly generated audio.

    Files are archived rather than permanently deleted.
    """

    archived = []

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for suffix in (
        "_snr.json",
        "_transcripts.json",
        "_review.csv",
        "_arabic_summary.json",
        "_review_summary.json",
        "_gemma_summaries.json",
        "_diarization.json",
    ):

        path = Path(metadata_dir) / f"{video_id}{suffix}"

        if path.exists():

            target = path.with_name(
                f"{path.stem}.stale_{stamp}{path.suffix}"
            )

            path.rename(target)

            archived.append(target.name)

    if archived:

        print(
            "[pipeline] Previous outputs archived: "
            + ", ".join(archived)
        )

    return archived


# ============================================================
# 6. INITIALIZE TRANSCRIPT RECORDS
# ============================================================

def _initialize_transcripts(
    video_id: str,
    segments: list,
    metadata_dir: Path = METADATA_DIR,
) -> Path:
    """
    Create a fresh transcript JSON file from the new segments.

    export_segments() creates:
        <video_id>_segments.json

    transcriber.py expects:
        <video_id>_transcripts.json

    Therefore, we copy the segment records into a new
    transcript JSON file before running either ASR engine.

    The records already contain segment information such as:
        segment_id
        audio_path
        start_sec
        end_sec
        duration_sec
        region_label
        boundary information

    The ASR engines subsequently add their own fields:
        asr_a_text
        asr_b_text
        and associated metadata.
    """

    metadata_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    transcripts_path = (
        metadata_dir / f"{video_id}_transcripts.json"
    )

    print(
        "[pipeline] Creating transcript metadata from "
        f"{len(segments)} exported segments..."
    )

    with transcripts_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            segments,
            f,
            ensure_ascii=False,
            indent=2,
        )

    # Verify that initialization actually succeeded.
    if not transcripts_path.is_file():

        raise FileNotFoundError(
            "Failed to initialize transcript metadata: "
            f"{transcripts_path}"
        )

    print(
        f"[pipeline] Transcript metadata initialized: "
        f"{transcripts_path}"
    )

    print(
        f"[pipeline] Initialized records: {len(segments)}"
    )

    return transcripts_path


def _run_post_segmentation_stages(
    video_id: str,
    segments: list,
    run_snr: bool,
    run_transcription: bool,
    transcription_limit: Optional[int],
    transcription_language: str,
    run_gemma_asr: bool,
    run_gemini_asr: bool,
    run_jais_asr: bool,
    report_stage,
) -> dict:
    """Run Stages 6–9 (SNR, ASR, normalization, evaluation/voting) on exported segments."""
    snr_records = None
    if run_snr:
        _banner(">>> STAGE 6: SIGNAL-TO-NOISE RATIO (WADA + FRAME ENERGY)")
        report_stage("Stage 6/9 · estimating SNR for every exported segment")
        snr_records = compute_snr_for_video(video_id, segments_dir=SEGMENTS_DIR)
        if snr_records:
            save_snr_records(video_id, snr_records)
            wada = sorted(r["snr_wada_db"] for r in snr_records if r["snr_wada_db"] is not None)
            if wada:
                median_wada = wada[len(wada) // 2]
                print(
                    f"[pipeline] WADA SNR over {len(wada)} clips: "
                    f"min {wada[0]:.1f} / median {median_wada:.1f} / max {wada[-1]:.1f} dB"
                )
        else:
            print("[pipeline] No segments to measure.")

    transcripts_path = None
    quality_summary_path = None
    voting_summary_path = None
    diarization_path = None

    if run_transcription:
        if not segments:
            print("[pipeline] No segments available for transcription.")
        else:
            transcripts_path = _initialize_transcripts(video_id=video_id, segments=segments)
            if not transcripts_path.exists():
                raise FileNotFoundError(f"Transcript JSON is missing before ASR: {transcripts_path}")

            _banner(">>> STAGE 7: ASR TRANSCRIPTION (WHISPER + COHERE)")
            report_stage("Stage 7/9 · transcribing the selected segments with both ASR engines")
            print("[pipeline] Starting both transcription engines.")
            print("[pipeline] Engine A: faster-whisper large-v3-turbo")
            print("[pipeline] Engine B: Cohere Transcribe Arabic")
            print(f"[pipeline] Transcript file: {transcripts_path}")

            transcriber.run_engines(
                video_ids=[video_id],
                engines="both",
                limit=transcription_limit,
                force=False,
                language=transcription_language,
            )
            if run_jais_asr:
                report_stage("Stage 7/9 · comparing segments with local Jais-ASR · EG")
                try:
                    transcriber.transcribe_video_jais_asr(
                        video_id,
                        limit=transcription_limit,
                        force=False,
                        language=transcription_language,
                    )
                except Exception as exc:
                    print(
                        "[pipeline] Jais-ASR comparison failed; continuing with "
                        f"saved model outputs. Details: {exc}"
                    )
                    report_stage("Stage 7/9 · Jais-ASR unavailable; continuing with saved model outputs")
            if run_gemma_asr:
                report_stage("Stage 7/9 · transcribing selected segments with optional Gemma 4 audio ASR")
                transcriber.transcribe_video_c(
                    video_id,
                    limit=transcription_limit,
                    force=False,
                    language=transcription_language,
                )
            if run_gemini_asr:
                report_stage("Stage 7/9 · comparing segments with Gemini audio ASR (last comparison)")
                try:
                    transcriber.transcribe_video_gemini(
                        video_id,
                        limit=transcription_limit,
                        force=False,
                        language=transcription_language,
                    )
                except Exception as exc:
                    print(
                        "[pipeline] Gemini comparison failed; continuing with "
                        f"saved model outputs. Details: {exc}"
                    )
                    report_stage("Stage 7/9 · Gemini unavailable; continuing with saved model outputs")

            if not transcripts_path.is_file():
                raise FileNotFoundError(f"Transcription did not produce the expected file: {transcripts_path}")
            print("[pipeline] Both ASR engines completed.")

            _banner(">>> STAGE 8: ARABIC TRANSCRIPT NORMALIZATION")
            report_stage("Stage 8/9 · normalizing Arabic transcripts for comparison")
            normalizer.normalize_video(video_id)
            print("[pipeline] Transcript normalization completed.")

            _banner(">>> STAGE 9: EQUAL-WEIGHT ASR VOTING")
            report_stage("Stage 9/9 · voting across available ASR transcripts")
            evaluator.evaluate_video(video_id, include_transcript_triage=False)
            quality_summary_path = METADATA_DIR / f"{video_id}_quality_summary.json"
            vote_summary = voter.evaluate_video(video_id)
            voting_summary_path = METADATA_DIR / f"{video_id}_voting_summary.json"
            print(f"[pipeline] Voting completed: {vote_summary['counts']}")

    return {
        "snr_records": snr_records,
        "transcripts_path": transcripts_path,
        "quality_summary_path": quality_summary_path,
        "voting_summary_path": voting_summary_path,
        "diarization_path": diarization_path,
    }


def collect_segment_files(inputs: Sequence[Union[str, Path]]) -> list[Path]:
    """Expand file/folder paths into an ordered, deduplicated list of audio files."""
    files: list[Path] = []
    seen: set[str] = set()
    for item in inputs:
        p = Path(str(item).strip().strip('"').strip("'")).expanduser()
        if p.is_dir():
            candidates = sorted(
                f for f in p.rglob("*")
                if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS
            )
        elif p.is_file():
            if p.suffix.lower() not in ALLOWED_EXTENSIONS:
                raise ValueError(f"Unsupported audio extension for segment '{p.name}': {p.suffix}")
            candidates = [p]
        else:
            raise FileNotFoundError(f"Segment path not found: {p}")
        for f in candidates:
            key = str(f.resolve())
            if key not in seen:
                seen.add(key)
                files.append(f)
    if not files:
        raise ValueError("No supported audio segment files were found.")
    return files


def _batch_video_id(files: Sequence[Path]) -> str:
    """Deterministic ASCII-safe recording ID for a batch of pre-segmented clips."""
    digest = hashlib.sha256()
    for path in files:
        file_hash = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                file_hash.update(chunk)
        digest.update(file_hash.hexdigest().encode("ascii"))
    return f"seg_{digest.hexdigest()[:12]}"


def run_segmented_pipeline(
    segment_inputs: Sequence[Union[str, Path]],
    dataset_name: Optional[str] = None,
    notes: Optional[str] = None,
    run_snr: bool = True,
    run_transcription: bool = False,
    transcription_limit: Optional[int] = None,
    progress_callback=None,
    transcription_language: str = "auto",
    run_gemma_asr: bool = False,
    run_gemini_asr: bool = False,
    run_jais_asr: bool = False,
) -> dict:
    """Run the pipeline on already-segmented clips, skipping classification and segmentation."""
    transcriber.validate_optional_asr_setup(
        run_gemini=run_gemini_asr,
        run_jais_asr=run_jais_asr,
    )
    files = collect_segment_files(segment_inputs)
    video_id = _batch_video_id(files)
    title = (dataset_name or "").strip() or (
        files[0].parent.name if len(files) > 1 and files[0].parent.name else files[0].stem
    )

    def report_stage(message: str) -> None:
        if progress_callback is not None:
            progress_callback(message)

    _banner(">>> STAGE 1 & 2: PREPARING PRE-SEGMENTED CLIPS (SKIPPING SEGMENTATION)")
    report_stage(f"Stage 2/9 · standardizing {len(files)} pre-segmented clip(s) (skipping segmentation)")

    SEGMENTS_DIR.mkdir(parents=True, exist_ok=True)
    for stale in SEGMENTS_DIR.glob(f"{video_id}_seg_*.wav"):
        stale.unlink()

    segments = []
    total_duration = 0.0
    for idx, src_path in enumerate(files, start=1):
        segment_id = f"{video_id}_seg_{idx:06d}"
        dest_wav = SEGMENTS_DIR / f"{segment_id}.wav"
        copied = False
        if src_path.suffix.lower() == ".wav":
            try:
                info = validate_audio(src_path)
                if info.get("valid"):
                    shutil.copy2(src_path, dest_wav)
                    copied = True
            except Exception:
                copied = False
        if not copied:
            extract_audio(src_path, dest_wav, sample_rate=16000, channels=1, overwrite=True)
        info = validate_audio(dest_wav)
        duration_sec = float(info["duration_seconds"])
        total_duration += duration_sec
        segments.append({
            "video_id": video_id,
            "segment_id": segment_id,
            "audio_path": f"data/segments/{segment_id}.wav",
            "source_file": src_path.name,
            "start_sec": 0.0,
            "end_sec": round(duration_sec, 3),
            "duration_sec": round(duration_sec, 3),
            "region_label": "speech",
            "confidence_score": 1.0,
            "boundary_method": "pre_segmented",
            "boundary_check": "auto_verified",
            "preferred_min_duration_sec": None,
            "preferred_max_duration_sec": None,
            "strict_word_boundaries": False,
            "cut_energy_db": None,
            "acoustic_depth_db": None,
            "alignment_confidence": None,
            "pause_ms": None,
            "pause_depth_db": None,
            "whisper_word_timestamps": [],
        })

    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = METADATA_DIR / f"{video_id}_segments.json"
    manifest_path.write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding="utf-8")

    metadata = {
        "video_id": video_id,
        "title": title,
        "source_type": "pre_segmented",
        "source_url": None,
        "notes": notes or DEFAULT_NOTES_FILE,
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "segment_count": len(segments),
        "audio_properties": {
            "duration_seconds": round(total_duration, 3),
            "sample_rate": 16000,
            "channels": 1,
            "processed_file": None,
        },
    }
    (METADATA_DIR / f"{video_id}.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    archived = _archive_stale_outputs(video_id)
    post = _run_post_segmentation_stages(
        video_id=video_id,
        segments=segments,
        run_snr=run_snr,
        run_transcription=run_transcription,
        transcription_limit=transcription_limit,
        transcription_language=transcription_language,
        run_gemma_asr=run_gemma_asr,
        run_gemini_asr=run_gemini_asr,
        run_jais_asr=run_jais_asr,
        report_stage=report_stage,
    )

    return {
        "metadata": metadata,
        "source_kind": "segments",
        "wav_path": None,
        "spec_plot": None,
        "env_plot": None,
        "regions": [],
        "segments": segments,
        "archived_results": archived,
        "snr_records": post["snr_records"],
        "transcripts_path": post["transcripts_path"],
        "diarization_path": post["diarization_path"],
        "quality_summary_path": post["quality_summary_path"],
        "voting_summary_path": post["voting_summary_path"],
    }


# ============================================================
# 7. MAIN PIPELINE
# ============================================================

def run_pipeline(
    url: str,
    notes: str = None,
    max_segments: int = None,
    run_snr: bool = True,
    run_transcription: bool = False,
    transcription_limit: int = None,
    progress_callback=None,
    transcription_language: str = "auto",
    segment_min_duration_sec: float = 5.0,
    segment_max_duration_sec: float = 15.0,
    run_gemma_asr: bool = False,
    run_gemini_asr: bool = False,
    run_jais_asr: bool = False,
) -> dict:
    """
    Execute the complete Arabic speech corpus pipeline.

    Parameters
    ----------
    url:
        YouTube URL or local audio/video file path.

    notes:
        Metadata notes or permissions information.

    max_segments:
        Optional limit on the number of clips exported.

    run_snr:
        Run Stage 6 if True.

    run_transcription:
        Run Stages 7, 8 and 9 if True.

    transcription_limit:
        Optional maximum number of newly exported segments to send through
        both ASR engines. Segmentation still exports the full requested set.

    transcription_language:
        ``auto`` uses Whisper's language detection and routes Cohere to Arabic
        or English per segment. ``ar`` and ``en`` force that language.

    run_gemini_asr / run_jais_asr:
        Optionally compare Gemini with a local Jais-ASR server.

    segment_min_duration_sec / segment_max_duration_sec:
        Preferred duration range for exported speech segments. In strict
        word-boundary mode, a segment may exceed the maximum if no suitable
        pause is found.

    progress_callback:
        Optional callable receiving a short message before each pipeline stage.

    Returns
    -------
    Dictionary containing generated pipeline assets.
    """

    # --------------------------------------------------------
    # Resolve input source
    # --------------------------------------------------------

    if segment_min_duration_sec <= 0 or segment_max_duration_sec <= segment_min_duration_sec:
        raise ValueError("Segment limits must satisfy 0 < minimum < maximum.")
    transcriber.validate_optional_asr_setup(
        run_gemini=run_gemini_asr,
        run_jais_asr=run_jais_asr,
    )

    kind, source = resolve_source(url)

    def report_stage(message: str) -> None:
        if progress_callback is not None:
            progress_callback(message)

    # ========================================================
    # STAGE 1 & 2: INGESTION AND EXTRACTION
    # ========================================================

    _banner(
        ">>> STAGE 1 & 2: INGESTION, EXTRACTION, AND VALIDATION"
        + (" (LOCAL FILE)" if kind == "file" else " (LINK)")
    )
    report_stage("Stage 1/2 · ingesting source and preparing validated audio")

    if kind == "url":

        metadata = ingest_video(
            url=source,
            notes=notes,
        )

    else:

        metadata = ingest_local_file(
            source,
            notes=notes,
        )

    video_id = metadata["video_id"]

    processed_rel_path = (
        metadata["audio_properties"]["processed_file"]
    )

    wav_path = PROJECT_ROOT / processed_rel_path

    total_duration = (
        metadata["audio_properties"]["duration_seconds"]
    )

    # ========================================================
    # STAGE 3: AUDIO VISUALIZATION
    # ========================================================

    _banner(">>> STAGE 3: AUDIO VISUALIZATION")
    report_stage("Stage 3/9 · generating waveform and spectrogram previews")

    slice_start = (
        60.0 if total_duration > 70.0 else 0.0
    )

    slice_duration = min(10.0, total_duration)

    spec_plot = plot_waveform_and_spectrogram(
        wav_path=wav_path,
        start_sec=slice_start,
        duration_sec=slice_duration,
        title_prefix=f"Preview: {metadata['title'][:25]}",
    )

    env_plot = plot_full_audio_envelope(
        wav_path=wav_path,
    )

    # ========================================================
    # STAGE 4: REGION CLASSIFICATION
    # ========================================================

    _banner(
        ">>> STAGE 4: REGION CLASSIFICATION "
        "(Speech / Silence / Music / Mixed)"
    )
    report_stage("Stage 4/9 · classifying speech, silence, music, and mixed regions")

    regions_file = (
        wav_path.parent / f"{video_id}_regions.json"
    )

    regions = classify_audio(
        wav_path=wav_path,
        output_path=regions_file,
    )

    word_timestamps_by_region = None
    _banner(">>> STAGE 5 PREPARATION: WHISPER WORD TIMESTAMPS")
    report_stage("Stage 5/9 · getting word boundaries from the existing Whisper model")
    alignment_model = None
    try:
        alignment_model = transcriber.load_whisper()
        word_timestamps_by_region = transcriber.get_word_timestamps_for_regions(
            model=alignment_model,
            wav_path=wav_path,
            regions=regions,
            language=transcription_language,
        )
    except Exception as exc:
        # Keep segmentation available when Whisper cannot provide alignments.
        print(
            "[pipeline] Whisper word-timestamp pass failed; "
            f"continuing with pause-based segmentation: {exc}"
        )
        word_timestamps_by_region = None
    finally:
        if alignment_model is not None:
            del alignment_model
            transcriber.unload_model()

    # ========================================================
    # STAGE 5: SPEECH SEGMENTATION
    # ========================================================

    _banner(
        ">>> STAGE 5: PAUSE/WHISPER-WORD-BASED SPEECH SEGMENTATION "
        f"({segment_min_duration_sec:g}-{segment_max_duration_sec:g}s preferred)"
    )
    report_stage(
        "Stage 5/9 · segmenting speech at pauses or Whisper word boundaries "
        f"({segment_min_duration_sec:g}-{segment_max_duration_sec:g}s preferred range)"
    )

    segments = export_segments(
        wav_path=wav_path,
        regions=regions,
        video_id=video_id,
        max_segments=max_segments,
        min_segment_duration_sec=segment_min_duration_sec,
        max_segment_duration_sec=segment_max_duration_sec,
        strict_word_boundaries=True,
        word_timestamps_by_region=word_timestamps_by_region,
    )

    # Validate segmentation output.
    if segments is None:

        raise RuntimeError(
            "export_segments() returned None. "
            "Check the return statement in segmenter.py."
        )

    if not isinstance(segments, list):

        raise TypeError(
            "export_segments() must return a list of segment "
            f"records, but returned {type(segments).__name__}."
        )

    # The clips may have been rewritten and renumbered.
    # Old transcript and SNR results are no longer reliable.

    archived = _archive_stale_outputs(video_id)

    post = _run_post_segmentation_stages(
        video_id=video_id,
        segments=segments,
        run_snr=run_snr,
        run_transcription=run_transcription,
        transcription_limit=transcription_limit,
        transcription_language=transcription_language,
        run_gemma_asr=run_gemma_asr,
        run_gemini_asr=run_gemini_asr,
        run_jais_asr=run_jais_asr,
        report_stage=report_stage,
    )
    snr_records = post["snr_records"]
    transcripts_path = post["transcripts_path"]
    quality_summary_path = post["quality_summary_path"]
    voting_summary_path = post["voting_summary_path"]
    diarization_path = post["diarization_path"]

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    _banner(
        "PIPELINE EXECUTION COMPLETE — SUMMARY OF ASSETS"
    )

    print(
        f"  • Source:          "
        f"{'local file' if kind == 'file' else 'link'}"
    )

    print(
        f"  • Video ID:        {video_id}"
    )

    print(
        f"  • Title:           {metadata['title']}"
    )

    print(
        f"  • Duration:        "
        f"{total_duration:.1f}s "
        f"({total_duration / 60:.1f} min)"
    )

    print(
        f"  • Processed WAV:   {processed_rel_path}"
    )

    print(
        f"  • Metadata JSON:   metadata/{video_id}.json"
    )

    print(
        f"  • Classified JSON: "
        f"data/processed/{video_id}_regions.json "
        f"({len(regions)} regions)"
    )

    print(
        f"  • Audio Segments:  "
        f"{len(segments)} clips in data/segments/"
    )

    if snr_records is not None:

        print(
            f"  • SNR JSON:        "
            f"metadata/{video_id}_snr.json "
            f"({len(snr_records)} clips)"
        )

    if transcripts_path is not None:

        print(
            f"  • Transcripts:     "
            f"metadata/{video_id}_transcripts.json"
        )

        print(
            "  • Normalization:   Completed for all saved model outputs"
        )

    if quality_summary_path is not None:

        print(
            f"  • Quality flags:   "
            f"metadata/{video_id}_quality_summary.json"
        )

    if voting_summary_path is not None:
        print(
            f"  • ASR voting:      "
            f"metadata/{video_id}_voting_summary.json"
        )

    print(
        f"  • Inspection Plot: outputs/plots/{spec_plot.name}"
    )

    print(
        f"  • Envelope Plot:   outputs/plots/{env_plot.name}"
    )

    print("=" * 65)

    # ========================================================
    # RETURN PIPELINE RESULTS
    # ========================================================

    return {
        "metadata": metadata,
        "source_kind": kind,
        "wav_path": wav_path,
        "spec_plot": spec_plot,
        "env_plot": env_plot,
        "regions": regions,
        "segments": segments,
        "archived_results": archived,
        "snr_records": snr_records,
        "transcripts_path": transcripts_path,
        "diarization_path": diarization_path,
        "quality_summary_path": quality_summary_path,
        "voting_summary_path": voting_summary_path,
    }


# ============================================================
# 8. INTERACTIVE ENTRY POINT
# ============================================================

def run_interactive_pipeline(
    max_segments: int = None,
    run_snr: bool = True,
):
    """
    Run the pipeline through interactive terminal prompts.

    CLI options such as --max-segments and --no-snr
    are passed into this function by main().
    """

    print("=" * 65)

    print(
        "   ARABIC SPEECH CORPUS — MASTER PROCESSING PIPELINE"
    )

    print("=" * 65)

    entered = input(
        "\n[?] Enter a YouTube URL, or the path "
        "of a local audio/video file: "
    ).strip()

    if not entered:

        print("[!] Nothing entered. Exiting.")

        return

    try:

        kind, _ = resolve_source(entered)

    except ValueError as exc:

        print(f"[!] {exc}")

        return

    notes = input(
        "[?] Enter notes/permissions [press Enter for default]: "
    ).strip()

    if not notes:

        notes = (
            DEFAULT_NOTES_FILE
            if kind == "file"
            else DEFAULT_NOTES_URL
        )

    answer = input(
        "[?] Run both ASR engines, normalization "
        "and evaluation after segmentation? [Y/n]: "
    ).strip().lower()

    run_pipeline(
        url=entered,
        notes=notes,
        max_segments=max_segments,
        run_snr=run_snr,
        run_transcription=answer in ("", "y", "yes"),
    )


# ============================================================
# 9. COMMAND-LINE ENTRY POINT
# ============================================================

def main(
    argv: Optional[Sequence[str]] = None,
) -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Run the complete Arabic speech corpus pipeline "
            "on a video link or local audio/video file."
        )
    )

    parser.add_argument(
        "source",
        nargs="?",
        help=(
            "Video URL or path of a local file. "
            "Omit to use interactive mode."
        ),
    )

    parser.add_argument(
        "--notes",
        help="Notes/permissions to store in metadata.",
    )

    parser.add_argument(
        "--max-segments",
        type=int,
        help="Export at most N clips (useful for testing).",
    )

    parser.add_argument(
        "--no-snr",
        action="store_true",
        help="Skip Stage 6.",
    )

    parser.add_argument(
        "--no-transcribe",
        action="store_true",
        help=(
            "Skip both ASR engines, normalization "
            "and evaluation."
        ),
    )

    parser.add_argument(
        "--segments",
        action="store_true",
        help="Treat source as a pre-segmented clip file or folder and skip segmentation.",
    )

    args = parser.parse_args(argv)

    # --------------------------------------------------------
    # Interactive mode
    # --------------------------------------------------------

    if args.source is None:

        run_interactive_pipeline(
            max_segments=args.max_segments,
            run_snr=not args.no_snr,
        )

        return 0

    if args.segments:
        run_segmented_pipeline(
            segment_inputs=[args.source],
            notes=args.notes or DEFAULT_NOTES_FILE,
            run_snr=not args.no_snr,
            run_transcription=not args.no_transcribe,
        )
        return 0

    # --------------------------------------------------------
    # Validate input
    # --------------------------------------------------------

    try:

        kind, _ = resolve_source(args.source)

    except ValueError as exc:

        print(f"[!] {exc}")

        return 1

    # --------------------------------------------------------
    # Execute pipeline
    # --------------------------------------------------------

    run_pipeline(
        url=args.source,

        notes=args.notes or (
            DEFAULT_NOTES_FILE
            if kind == "file"
            else DEFAULT_NOTES_URL
        ),

        max_segments=args.max_segments,

        run_snr=not args.no_snr,

        run_transcription=not args.no_transcribe,
    )

    return 0


# ============================================================
# 10. SCRIPT EXECUTION
# ============================================================

if __name__ == "__main__":

    sys.exit(main())
