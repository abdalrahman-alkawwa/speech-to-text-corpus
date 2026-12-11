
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
import json
import re
import sys

from datetime import datetime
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

from src.ingest import ingest_video
from src.local_ingest import ingest_local_file

from src.visualizer import (
    plot_waveform_and_spectrogram,
    plot_full_audio_envelope,
)

from src.classifier import classify_audio
from src.segmenter import export_segments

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
    cloud_asr_limit: Optional[int] = 20,
    run_diarization: bool = False,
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

    run_diarization:
        Run local speaker diarization and create reviewed speaker-turn transcripts.

    run_gemini_asr / run_jais_asr:
        Optionally compare Gemini with a local Jais-ASR server.

    cloud_asr_limit:
        Maximum number of segments sent to each optional comparison engine.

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
    if cloud_asr_limit is not None and cloud_asr_limit < 1:
        raise ValueError("cloud_asr_limit must be positive or None.")

    cloud_comparison_limit = cloud_asr_limit
    if transcription_limit is not None:
        cloud_comparison_limit = (
            min(cloud_asr_limit, transcription_limit)
            if cloud_asr_limit is not None
            else transcription_limit
        )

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

    # ========================================================
    # STAGE 6: SIGNAL-TO-NOISE RATIO
    # ========================================================

    snr_records = None

    if run_snr:

        _banner(
            ">>> STAGE 6: SIGNAL-TO-NOISE RATIO "
            "(WADA + FRAME ENERGY)"
        )
        report_stage("Stage 6/9 · estimating SNR for every exported segment")

        snr_records = compute_snr_for_video(
            video_id
        )

        if snr_records:

            save_snr_records(
                video_id,
                snr_records,
            )

            wada = sorted(
                r["snr_wada_db"]
                for r in snr_records
                if r["snr_wada_db"] is not None
            )

            if wada:

                median_wada = wada[len(wada) // 2]

                print(
                    f"[pipeline] WADA SNR over {len(wada)} clips: "
                    f"min {wada[0]:.1f} / "
                    f"median {median_wada:.1f} / "
                    f"max {wada[-1]:.1f} dB"
                )

        else:

            print("[pipeline] No segments to measure.")

    # ========================================================
    # STAGES 7, 8 & 9: ASR, NORMALIZATION AND EVALUATION
    # ========================================================

    transcripts_path = None
    quality_summary_path = None
    voting_summary_path = None
    diarization_path = None

    if run_transcription:

        if not segments:

            print(
                "[pipeline] No segments available "
                "for transcription."
            )

        else:

            # ------------------------------------------------
            # PREPARE TRANSCRIPT RECORDS
            # ------------------------------------------------

            # IMPORTANT:
            # This MUST happen before run_engines().
            #
            # The transcriber loads the existing transcript
            # JSON file. It does not initialize it itself.
            #
            # We create it from the newly exported segments.

            transcripts_path = _initialize_transcripts(
                video_id=video_id,
                segments=segments,
            )

            # Confirm the file exists before loading ASR models.
            if not transcripts_path.exists():

                raise FileNotFoundError(
                    "Transcript JSON is missing before ASR: "
                    f"{transcripts_path}"
                )

            # ------------------------------------------------
            # STAGE 7: BOTH ASR ENGINES
            # ------------------------------------------------

            _banner(
                ">>> STAGE 7: ASR TRANSCRIPTION "
                "(WHISPER + COHERE)"
            )
            report_stage("Stage 7/9 · transcribing the selected segments with both ASR engines")

            print(
                "[pipeline] Starting both transcription engines."
            )

            print(
                "[pipeline] Engine A: faster-whisper large-v3-turbo"
            )

            print(
                "[pipeline] Engine B: Cohere Transcribe Arabic"
            )

            print(
                f"[pipeline] Transcript file: {transcripts_path}"
            )

            # run_engines() handles the complete model lifecycle:
            #
            # 1. Load Whisper.
            # 2. Transcribe all segments.
            # 3. Unload Whisper and release GPU memory.
            # 4. Load Cohere.
            # 5. Transcribe all segments.
            # 6. Unload Cohere and release GPU memory.
            # TEMPORARY CUDA DIAGNOSTICS
            import ctranslate2
            import os

            print("\n[CUDA DIAGNOSTICS]")
            print("CUDA devices:", ctranslate2.get_cuda_device_count())
            print("DLL handles:", len(transcriber._DLL_HANDLES))
            print("PATH contains cuBLAS:", "cublas" in os.environ.get("PATH", "").lower())
            print("[END CUDA DIAGNOSTICS]\n")

            transcriber.run_engines(
                video_ids=[video_id],
                engines="both",
                limit=transcription_limit,
                force=False,
                language=transcription_language,
            )
            if run_jais_asr:
                report_stage("Stage 7/9 · comparing segments with local Jais-ASR · EG")
                transcriber.transcribe_video_jais_asr(
                    video_id,
                    limit=cloud_comparison_limit,
                    force=False,
                    language=transcription_language,
                )
            if run_gemma_asr:
                report_stage("Stage 7/9 · transcribing selected segments with optional Gemma 4 audio ASR")
                transcriber.transcribe_video_c(
                    video_id,
                    limit=transcription_limit,
                    force=False,
                    language=transcription_language,
                )
            # Run cloud Gemini after every local comparison. If its API call
            # fails or times out, retain the completed local transcripts and
            # continue through normalization and triage.
            if run_gemini_asr:
                report_stage("Stage 7/9 · comparing segments with Gemini audio ASR (last comparison)")
                try:
                    transcriber.transcribe_video_gemini(
                        video_id,
                        limit=cloud_comparison_limit,
                        force=False,
                        language=transcription_language,
                    )
                except Exception as exc:
                    print(
                        "[pipeline] Gemini comparison failed; continuing with "
                        f"saved model outputs. Details: {exc}"
                    )
                    report_stage(
                        "Stage 7/9 · Gemini unavailable; continuing with saved model outputs"
                    )

            if run_diarization:
                try:
                    from src import diarizer

                    report_stage("Stage 7/9 · identifying speaker turns in the full recording")
                    diarization_result = diarizer.diarize_recording(wav_path)
                    diarization_path = diarizer.save_diarization(video_id, diarization_result)
                    diarized_segments = diarizer.map_turns_to_segments(
                        diarization_result["turns"], segments
                    )

                    # Run turn-level ASR only for the selected ASR subset when a limit is set.
                    turn_segment_count = (
                        min(len(diarized_segments), int(transcription_limit))
                        if transcription_limit is not None else len(diarized_segments)
                    )
                    whisper_for_turns = None
                    try:
                        whisper_for_turns = transcriber.load_whisper()
                        transcribed_turn_segments = diarizer.transcribe_turn_text(
                            wav_path,
                            diarized_segments[:turn_segment_count],
                            whisper_for_turns,
                            language=transcription_language,
                        )
                    finally:
                        if whisper_for_turns is not None:
                            del whisper_for_turns
                            transcriber.unload_model()

                    transcribed_by_id = {
                        segment["segment_id"]: segment
                        for segment in transcribed_turn_segments
                    }
                    diarized_segments = [
                        transcribed_by_id.get(segment["segment_id"], segment)
                        for segment in diarized_segments
                    ]
                    segments_manifest = METADATA_DIR / f"{video_id}_segments.json"
                    with segments_manifest.open("w", encoding="utf-8") as handle:
                        json.dump(diarized_segments, handle, ensure_ascii=False, indent=2)
                    transcript_records = transcriber.load_records(transcripts_path)
                    segment_turns = {
                        segment["segment_id"]: segment.get("speaker_turns", [])
                        for segment in diarized_segments
                    }
                    for record in transcript_records:
                        record["speaker_turns"] = segment_turns.get(record.get("segment_id"), [])
                    transcriber.save_records(transcripts_path, transcript_records)
                    segments = diarized_segments
                    print(
                        f"[pipeline] Speaker turns saved to {diarization_path}; "
                        f"mapped across {len(segments)} segments."
                    )
                except Exception as exc:
                    print(
                        "[pipeline] Speaker diarization failed; continuing with "
                        f"the saved ASR transcripts. Details: {exc}"
                    )
                    report_stage(
                        "Stage 7/9 · speaker diarization unavailable; continuing with ASR results"
                    )

            # Confirm the transcript file still exists.
            if not transcripts_path.is_file():

                raise FileNotFoundError(
                    "Transcription did not produce the expected "
                    f"file: {transcripts_path}"
                )

            print(
                "[pipeline] Both ASR engines completed."
            )

            # ------------------------------------------------
            # STAGE 8: NORMALIZATION
            # ------------------------------------------------

            _banner(
                ">>> STAGE 8: ARABIC TRANSCRIPT NORMALIZATION"
            )
            report_stage("Stage 8/9 · normalizing Arabic transcripts for comparison")

            print(
                "[pipeline] Normalizing Engine A and Engine B transcripts."
            )

            normalizer.normalize_video(
                video_id
            )

            print(
                "[pipeline] Transcript normalization completed."
            )

            # ------------------------------------------------
            # STAGE 9: MODEL VOTING AND INDEPENDENT QUALITY FLAGS
            # ------------------------------------------------

            _banner(
                ">>> STAGE 9: EQUAL-WEIGHT ASR VOTING"
            )
            report_stage("Stage 9/9 · voting across available ASR transcripts")

            print(
                "[pipeline] Calculating A/B diagnostics and independent quality flags."
            )

            evaluator.evaluate_video(
                video_id, include_transcript_triage=False
            )

            quality_summary_path = (
                METADATA_DIR
                / f"{video_id}_quality_summary.json"
            )

            vote_summary = voter.evaluate_video(video_id)
            voting_summary_path = METADATA_DIR / f"{video_id}_voting_summary.json"

            print(
                f"[pipeline] Voting completed: {vote_summary['counts']}"
            )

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
