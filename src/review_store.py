
"""
src/review_store.py
===================
Stage 10: CSV-based review data layer.

The per-video CSV is the single source of truth for human annotations.
The JSON files provide the original segment, SNR, and ASR information.

CSV columns:
    start, end, label, snr, quality,
    model_A_transcript, model_B_transcript,
    final_transcript, status, segment_id, plus review/audit fields.
"""

import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA_DIR = PROJECT_ROOT / "metadata"

CSV_COLUMNS = [
    "start",
    "end",
    "label",
    "snr",
    "quality",
    "model_A_transcript",
    "model_A_language",
    "model_B_transcript",
    "model_B_language",
    "model_C_transcript",
    "model_C_language",
    "model_D_transcript",
    "model_D_language",
    "model_D_engine",
    "model_E_transcript",
    "model_E_language",
    "model_E_engine",
    "model_F_transcript",
    "model_F_language",
    "model_F_engine",
    "vote_text",
    "vote_status",
    "vote_model_count",
    "vote_models_json",
    "vote_word_slots_json",
    "vote_reasons_json",
    "quality_flags_json",
    "normalization_flags_json",
    "speaker_turns_json",
    "speaker_reviewed_by",
    "gemma_msa_text",
    "gemma_msa_model",
    "gemma_punctuated_text",
    "gemma_punctuated_model",
    "final_transcript",
    "human_reviewed_by",
    "status",
    "review_status",
    "quality_check_status",
    "quality_checked_by",
    "quality_checked_at",
    "automatic_status",
    "segment_id",
    "source_file",
    "audio_file",
    "changed_by",
    "changed_at",
    "change_log",
]

STATUSES = ("pending", "accepted", "corrected", "rejected")
CORPUS_STATUSES = ("accepted", "human_choice", "difficult", "deleted")
VOTE_ORDER = {"insufficient_models": 0, "needs_review": 1, "accepted": 2}
SNR_CLEAN_THRESHOLD_DB = 20.0


# --------------------------------------------------------------------------- #
# Basic helpers
# --------------------------------------------------------------------------- #
def clean_text(text: Optional[str]) -> Optional[str]:
    """Collapse runs of whitespace."""
    return None if text is None else " ".join(str(text).split())


_clean = clean_text


def _separate_flag_types(record: Dict[str, Any]) -> tuple[List[str], List[str]]:
    """Separate legacy normalization warnings from audio/model quality flags."""
    quality = record.get("quality_flags") or []
    normalization = record.get("normalization_flags") or []
    if isinstance(quality, str):
        quality = [quality]
    if isinstance(normalization, str):
        normalization = [normalization]
    audio_flags = [str(flag) for flag in quality if not str(flag).startswith("norm_")]
    normalization_flags = [str(flag) for flag in normalization]
    normalization_flags.extend(
        str(flag) for flag in quality if str(flag).startswith("norm_")
    )
    return sorted(set(audio_flags)), sorted(set(normalization_flags))


def _load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def csv_path(video_id: str, metadata_dir: Path = METADATA_DIR) -> Path:
    return Path(metadata_dir) / f"{video_id}_review.csv"


def _initial_status(record: Dict[str, Any]) -> str:
    """
    Convert the existing pipeline annotation fields into review status.

    A segment marked not_required and automatically accepted is accepted.
    Everything else starts pending.
    """
    annotation_status = record.get("annotation_status")
    automatic_status = record.get("automatic_status")

    if record.get("vote_status") == "accepted":
        return "accepted"

    if annotation_status == "not_required" and automatic_status == "accepted":
        return "accepted"

    if annotation_status in STATUSES:
        return annotation_status

    return "pending"


def _corpus_status(vote_status: Optional[str]) -> str:
    """Map voting outcomes to the project CSV's corpus statuses."""
    if vote_status == "accepted":
        return "accepted"
    if vote_status == "needs_review":
        return "human_choice"
    return "difficult"


def _refresh_vote_fields(row: Dict[str, Any]) -> Dict[str, Any]:
    """Compute the vote from the latest model text in a CSV row."""
    from src.voter import vote_record

    vote_input: Dict[str, Any] = {}
    for letter in "abcdef":
        model = letter.upper()
        vote_input[f"asr_{letter}_text"] = row.get(f"model_{model}_transcript")
        vote_input[f"asr_{letter}_language"] = row.get(f"model_{model}_language")
        engine_field = f"model_{model}_engine"
        if engine_field in row:
            vote_input[f"asr_{letter}_engine"] = row.get(engine_field)
    vote = vote_record(vote_input)
    row.update({
        "vote_text": vote["vote_text"],
        "vote_status": vote["vote_status"],
        "vote_model_count": vote["vote_model_count"],
        "vote_models_json": json.dumps(vote["vote_models"], ensure_ascii=False),
        "vote_word_slots_json": json.dumps(vote["vote_word_slots"], ensure_ascii=False),
        "vote_reasons_json": json.dumps(vote["vote_reasons"], ensure_ascii=False),
    })
    return vote


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    """Write the CSV through a temporary file to reduce partial-write risk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")

    with open(temporary_path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in CSV_COLUMNS})

    temporary_path.replace(path)


# --------------------------------------------------------------------------- #
# CSV generation and loading
# --------------------------------------------------------------------------- #
def list_videos(metadata_dir: Path = METADATA_DIR) -> List[str]:
    """Find video IDs from the existing transcript JSON files."""
    return sorted(
        p.name[:-len("_transcripts.json")]
        for p in Path(metadata_dir).glob("*_transcripts.json")
    )


def ensure_csv(
    video_id: str,
    metadata_dir: Path = METADATA_DIR,
) -> Path:
    """
    Create the per-video review CSV if it does not exist.

    If it already exists, preserve reviewer-controlled fields, timing,
    attribution, and manual segment rows.

    Original timing, SNR, and model transcripts are refreshed from JSON.
    """
    metadata_dir = Path(metadata_dir)
    output_path = csv_path(video_id, metadata_dir)

    transcripts_path = metadata_dir / f"{video_id}_transcripts.json"
    segments_path = metadata_dir / f"{video_id}_segments.json"
    snr_path = metadata_dir / f"{video_id}_snr.json"

    if not transcripts_path.exists():
        raise FileNotFoundError(f"Transcript JSON not found: {transcripts_path}")

    transcripts = _load_json(transcripts_path)
    segments = _load_json(segments_path) if segments_path.exists() else []
    snr_records = _load_json(snr_path) if snr_path.exists() else []

    segment_by_id = {r["segment_id"]: r for r in segments}
    snr_by_id = {r["segment_id"]: r for r in snr_records}

    # Read previous annotations, if a CSV already exists.
    old_rows = {}
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("segment_id"):
                    old_rows[row["segment_id"]] = row

    new_rows = []

    for record in transcripts:
        sid = record["segment_id"]
        audio_quality_flags, transcript_normalization_flags = _separate_flag_types(record)
        previous = old_rows.get(sid, {})
        has_model_transcript = bool(
            clean_text(record.get("asr_a_text"))
            or clean_text(record.get("asr_b_text"))
            or clean_text(record.get("asr_c_text"))
            or clean_text(record.get("asr_d_text"))
            or clean_text(record.get("asr_e_text"))
            or clean_text(record.get("asr_f_text"))
        )
        has_speaker_turns = bool(record.get("speaker_turns"))
        has_saved_human_work = bool(
            clean_text(previous.get("final_transcript"))
            or clean_text(previous.get("gemma_msa_text"))
            or clean_text(previous.get("gemma_punctuated_text"))
            or clean_text(previous.get("changed_by"))
            or previous.get("review_status") in ("accepted", "corrected", "rejected")
        )

        has_quality_flags = bool(audio_quality_flags)

        # Segmentation can produce many more clips than the user selects for
        # transcription. Keep those untouched clips out of review/export until
        # at least one engine has supplied text, speaker turns, quality flags,
        # or saved human work. Retain rows with prior human work so refreshing
        # the CSV never discards an annotation.
        if (
            not has_model_transcript
            and not has_speaker_turns
            and not has_saved_human_work
            and not has_quality_flags
        ):
            continue

        segment = segment_by_id.get(sid, {})
        snr = snr_by_id.get(sid, {})
        snr_value = snr.get("snr_wada_db", "")
        try:
            initial_quality = (
                "clean" if float(snr_value) >= SNR_CLEAN_THRESHOLD_DB else "noisy"
            ) if snr_value not in (None, "") else ""
        except (TypeError, ValueError):
            initial_quality = ""

        # Segment manifest is the preferred source for timing and region label.
        start = segment.get("start_sec", record.get("start_sec", ""))
        end = segment.get("end_sec", record.get("end_sec", ""))
        original_label = segment.get("region_label", record.get("region_label", ""))

        row = {
            "start": start,
            "end": end,
            "label": original_label,
            "snr": snr_value,
            "quality": initial_quality,
            "model_A_transcript": record.get("asr_a_text", ""),
            "model_A_language": record.get("asr_a_language", ""),
            "model_B_transcript": record.get("asr_b_text", ""),
            "model_B_language": record.get("asr_b_language", ""),
            "model_C_transcript": record.get("asr_c_text", ""),
            "model_C_language": record.get("asr_c_language", ""),
            "model_D_transcript": record.get("asr_d_text", ""),
            "model_D_language": record.get("asr_d_language", ""),
            "model_D_engine": record.get("asr_d_engine", ""),
            "model_E_transcript": record.get("asr_e_text", ""),
            "model_E_language": record.get("asr_e_language", ""),
            "model_E_engine": record.get("asr_e_engine", ""),
            "model_F_transcript": record.get("asr_f_text", ""),
            "model_F_language": record.get("asr_f_language", ""),
            "model_F_engine": record.get("asr_f_engine", ""),
            "vote_text": record.get("vote_text", ""),
            "vote_status": record.get("vote_status", "insufficient_models"),
            "vote_model_count": record.get("vote_model_count", 0),
            "vote_models_json": json.dumps(record.get("vote_models", []), ensure_ascii=False),
            "vote_word_slots_json": json.dumps(record.get("vote_word_slots", []), ensure_ascii=False),
            "vote_reasons_json": json.dumps(record.get("vote_reasons", []), ensure_ascii=False),
            "quality_flags_json": json.dumps(audio_quality_flags, ensure_ascii=False),
            "normalization_flags_json": json.dumps(transcript_normalization_flags, ensure_ascii=False),
            "speaker_turns_json": json.dumps(record.get("speaker_turns", []), ensure_ascii=False),
            "speaker_reviewed_by": "",
            "gemma_msa_text": record.get("gemma_msa_text", ""),
            "gemma_msa_model": record.get("gemma_msa_model", ""),
            "gemma_punctuated_text": record.get("gemma_punctuated_text", ""),
            "gemma_punctuated_model": record.get("gemma_punctuated_model", ""),
            # The automatic transcript contains only words with a strict
            # majority of successful model outputs. A reviewer fills unresolved
            # gaps before accepting.
            "final_transcript": record.get("vote_text", ""),
            "human_reviewed_by": "",
            "status": _corpus_status(record.get("vote_status")),
            "review_status": _initial_status(record),
            "quality_check_status": (
                "pending" if audio_quality_flags else "not_required"
            ),
            "quality_checked_by": "",
            "quality_checked_at": "",
            "automatic_status": _corpus_status(record.get("vote_status")),
            "segment_id": sid,
            "source_file": record.get("source_file") or segment.get("source_file", ""),
            "audio_file": record.get("audio_path") or segment.get("audio_path", ""),
            "changed_by": "",
            "changed_at": "",
            "change_log": "[]",
        }

        has_human_decision = False
        # Preserve fields that a reviewer may already have edited.
        if previous:
            try:
                previous_quality_flags = json.loads(
                    previous.get("quality_flags_json") or "null"
                )
            except (TypeError, json.JSONDecodeError):
                previous_quality_flags = None
            if previous_quality_flags is None:
                previous_quality_flags = _separate_flag_types({
                    "quality_flags": previous.get("quality_flags", []),
                    "normalization_flags": [],
                })[0]
            previous_quality_flags = sorted(set(
                str(flag) for flag in (previous_quality_flags or [])
                if not str(flag).startswith("norm_")
            ))
            same_quality_flags = previous_quality_flags == audio_quality_flags
            prior_workflow = previous.get("review_status") or previous.get("status", "")
            if prior_workflow not in STATUSES and prior_workflow != "deleted":
                prior_workflow = (
                    prior_workflow if prior_workflow in STATUSES
                    else _initial_status(record)
                )
            prior_corpus = previous.get("status", "")
            has_human_decision = (
                prior_workflow in ("corrected", "rejected")
                or (
                    prior_workflow == "accepted"
                    and bool(previous.get("human_reviewed_by"))
                )
            )
            if prior_workflow == "deleted" or prior_corpus == "deleted":
                row["review_status"] = "deleted"
                row["status"] = "deleted"
            elif has_human_decision:
                row["review_status"] = prior_workflow
                if prior_corpus in CORPUS_STATUSES:
                    row["status"] = prior_corpus
                elif prior_workflow in ("accepted", "corrected"):
                    row["status"] = "accepted"
                elif prior_workflow == "rejected":
                    row["status"] = "difficult"
                else:
                    row["status"] = row["automatic_status"]
            else:
                row["review_status"] = _initial_status(record)
            for field in (
                "start", "end", "label", "quality", "final_transcript", "audio_file",
                "model_C_transcript", "model_C_language",
                "model_D_transcript", "model_D_language",
                "model_D_engine", "model_E_transcript", "model_E_language",
                "model_E_engine", "model_F_transcript", "model_F_language",
                "model_F_engine",
                "speaker_turns_json", "speaker_reviewed_by",
                "changed_by", "changed_at", "change_log", "gemma_msa_text", "gemma_msa_model",
                "gemma_punctuated_text", "gemma_punctuated_model",
                "human_reviewed_by", "quality_check_status", "quality_checked_by",
                "quality_checked_at",
            ):
                if field in previous:
                    if field == "speaker_turns_json" and previous.get(field) in ("", "[]", None):
                        # A blank/empty legacy CSV value must not hide newly
                        # generated diarization turns from the transcript JSON.
                        continue
                    if field in ("quality_check_status", "quality_checked_by", "quality_checked_at") and not same_quality_flags:
                        continue
                    if field in (
                        "model_C_transcript", "model_C_language",
                        "model_D_transcript", "model_D_language", "model_D_engine",
                        "model_E_transcript", "model_E_language", "model_E_engine",
                        "model_F_transcript", "model_F_language", "model_F_engine",
                    ) and not clean_text(previous.get(field)):
                        # A blank cell from an older CSV must not erase an
                        # optional model result newly written to the transcript JSON.
                        continue
                    if field == "final_transcript" and not has_human_decision:
                        # Refresh the auto-generated transcript, including its
                        # partial form when some word slots lack a strict majority.
                        continue
                    row[field] = previous[field]

        vote = _refresh_vote_fields(row)
        if not audio_quality_flags:
            row["quality_check_status"] = "not_required"
        elif row.get("quality_check_status") != "checked":
            row["quality_check_status"] = "pending"
        row["automatic_status"] = _corpus_status(vote["vote_status"])
        if not has_human_decision:
            row["status"] = row["automatic_status"]
            row["review_status"] = _initial_status({"vote_status": vote["vote_status"]})
            row["final_transcript"] = vote["vote_text"]

        new_rows.append(row)

    new_rows.sort(key=lambda r: r["segment_id"])
    # Keep manually added/split/merged rows, which do not exist in the
    # machine-generated transcript JSON. Their CSV record is authoritative.
    known_ids = {row["segment_id"] for row in new_rows}
    generated_ids = {record["segment_id"] for record in transcripts}
    for sid, previous in old_rows.items():
        if sid not in known_ids:
            if sid in generated_ids:
                # This is a machine-generated segment that has not been
                # transcribed yet, rather than a manually added CSV row.
                # Leave it out until an engine transcript or human annotation
                # exists.
                continue
            manual = {column: previous.get(column, "") for column in CSV_COLUMNS}
            new_rows.append(manual)
    def _time_order(row):
        try:
            start_time = float(row.get("start", ""))
        except (TypeError, ValueError):
            start_time = float("inf")
        return start_time, row["segment_id"]

    new_rows.sort(key=_time_order)
    _write_csv(output_path, new_rows)
    return output_path


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def load_clips(
    video_id: str,
    metadata_dir: Path = METADATA_DIR,
    root: Path = PROJECT_ROOT,
    include_unreviewed: bool = False,
) -> List[Dict[str, Any]]:
    """
    Load review rows from CSV and enrich them with supplementary JSON metadata.

    CSV values are authoritative for the ten review columns.
    """
    metadata_dir = Path(metadata_dir)
    ensure_csv(video_id, metadata_dir)

    rows = _read_csv(csv_path(video_id, metadata_dir))

    transcripts_path = metadata_dir / f"{video_id}_transcripts.json"
    segments_path = metadata_dir / f"{video_id}_segments.json"
    snr_path = metadata_dir / f"{video_id}_snr.json"

    transcripts = _load_json(transcripts_path)
    segments = _load_json(segments_path) if segments_path.exists() else []
    snr_records = _load_json(snr_path) if snr_path.exists() else []

    transcript_by_id = {r["segment_id"]: r for r in transcripts}
    segment_by_id = {r["segment_id"]: r for r in segments}
    snr_by_id = {r["segment_id"]: r for r in snr_records}

    clips = []

    for row in rows:
        sid = row["segment_id"]
        transcript = transcript_by_id.get(sid, {})
        segment = segment_by_id.get(sid, {})
        snr_record = snr_by_id.get(sid, {})

        # Start with supplementary transcript metadata.
        clip = dict(transcript)
        clip.update(segment)
        if not clip.get("whisper_word_timestamps") and transcript.get("whisper_word_timestamps"):
            clip["whisper_word_timestamps"] = transcript["whisper_word_timestamps"]

        # CSV is authoritative for review fields.
        clip.update(row)

        # Manual and structurally edited segments can receive fresh ASR
        # results directly in the review CSV, without a transcript JSON row.
        clip["asr_a_text"] = row.get("model_A_transcript") or clip.get("asr_a_text", "")
        clip["asr_a_language"] = row.get("model_A_language") or clip.get("asr_a_language")
        clip["asr_b_text"] = row.get("model_B_transcript") or clip.get("asr_b_text", "")
        clip["asr_b_language"] = row.get("model_B_language") or clip.get("asr_b_language")
        clip["asr_c_text"] = row.get("model_C_transcript") or clip.get("asr_c_text", "")
        clip["asr_c_language"] = row.get("model_C_language") or clip.get("asr_c_language")
        clip["asr_d_text"] = row.get("model_D_transcript") or clip.get("asr_d_text", "")
        clip["asr_d_language"] = row.get("model_D_language") or clip.get("asr_d_language")
        clip["asr_d_engine"] = row.get("model_D_engine") or clip.get("asr_d_engine")
        clip["asr_e_text"] = row.get("model_E_transcript") or clip.get("asr_e_text", "")
        clip["asr_e_language"] = row.get("model_E_language") or clip.get("asr_e_language")
        clip["asr_e_engine"] = row.get("model_E_engine") or clip.get("asr_e_engine")
        clip["asr_f_text"] = row.get("model_F_transcript") or clip.get("asr_f_text", "")
        clip["asr_f_language"] = row.get("model_F_language") or clip.get("asr_f_language")
        clip["asr_f_engine"] = row.get("model_F_engine") or clip.get("asr_f_engine")
        clip["vote_text"] = row.get("vote_text") or clip.get("vote_text", "")
        clip["vote_status"] = row.get("vote_status") or clip.get("vote_status", "insufficient_models")
        clip["vote_model_count"] = _as_float(row.get("vote_model_count")) or clip.get("vote_model_count", 0)
        for field, csv_field in (
            ("vote_models", "vote_models_json"),
            ("vote_word_slots", "vote_word_slots_json"),
            ("vote_reasons", "vote_reasons_json"),
        ):
            try:
                clip[field] = json.loads(
                    row.get(csv_field)
                    or json.dumps(clip.get(field, []), ensure_ascii=False)
                )
            except (TypeError, json.JSONDecodeError):
                clip[field] = clip.get(field, []) or []
        clip["vote_unresolved_words"] = sum(
            not slot.get("resolved", False)
            for slot in clip.get("vote_word_slots", [])
        )
        try:
            saved_quality_flags = json.loads(row.get("quality_flags_json") or "null")
        except (TypeError, json.JSONDecodeError):
            saved_quality_flags = None
        try:
            saved_normalization_flags = json.loads(row.get("normalization_flags_json") or "null")
        except (TypeError, json.JSONDecodeError):
            saved_normalization_flags = None
        fallback_quality_flags, fallback_normalization_flags = _separate_flag_types(transcript)
        if saved_quality_flags is None:
            clip["quality_flags"] = fallback_quality_flags
        else:
            clip["quality_flags"] = [
                str(flag) for flag in (saved_quality_flags or [])
                if not str(flag).startswith("norm_")
            ]
        if saved_normalization_flags is None:
            clip["normalization_flags"] = fallback_normalization_flags
        else:
            clip["normalization_flags"] = sorted(set(
                [str(flag) for flag in (saved_normalization_flags or [])]
                + [str(flag) for flag in (saved_quality_flags or []) if str(flag).startswith("norm_")]
                + fallback_normalization_flags
            ))
        clip["quality_check_status"] = row.get("quality_check_status") or (
            "pending" if clip.get("quality_flags") else "not_required"
        )
        if not clip.get("quality_flags"):
            clip["quality_check_status"] = "not_required"
        try:
            clip["speaker_turns"] = json.loads(
                row.get("speaker_turns_json")
                or json.dumps(clip.get("speaker_turns", []), ensure_ascii=False)
            )
        except (TypeError, json.JSONDecodeError):
            clip["speaker_turns"] = clip.get("speaker_turns", []) or []

        clip["video_id"] = video_id
        clip["start_sec"] = _as_float(row.get("start"))
        clip["end_sec"] = _as_float(row.get("end"))
        clip["region_label"] = segment.get(
            "region_label", transcript.get("region_label")
        )
        clip["snr_wada_db"] = _as_float(row.get("snr"))
        clip["snr_segmental_db"] = snr_record.get("snr_segmental_db")

        if clip["start_sec"] is not None and clip["end_sec"] is not None:
            clip["duration_sec"] = clip["end_sec"] - clip["start_sec"]

        audio_path = row.get("audio_file") or transcript.get("audio_path") or segment.get("audio_path")
        clip["source_file"] = (
            row.get("source_file")
            or segment.get("source_file")
            or transcript.get("source_file")
            or ""
        )
        clip["audio_path"] = audio_path
        clip["audio_abspath"] = (
            str(Path(root) / audio_path) if audio_path else None
        )

        clips.append(clip)

    if include_unreviewed:
        # The review CSV intentionally omits untouched clips with no ASR or
        # human work. Browsing needs the full segment manifest so users can
        # listen to every exported voice clip, including not-yet-transcribed ones.
        included_ids = {clip["segment_id"] for clip in clips}
        for segment in segments:
            sid = segment.get("segment_id")
            if not sid or sid in included_ids:
                continue

            transcript = transcript_by_id.get(sid, {})
            audio_quality_flags, transcript_normalization_flags = _separate_flag_types(transcript)
            clip = dict(transcript)
            clip.update(segment)
            if not clip.get("whisper_word_timestamps") and transcript.get("whisper_word_timestamps"):
                clip["whisper_word_timestamps"] = transcript["whisper_word_timestamps"]
            start = segment.get("start_sec", transcript.get("start_sec", ""))
            end = segment.get("end_sec", transcript.get("end_sec", ""))
            audio_path = segment.get("audio_path") or transcript.get("audio_path")
            clip.update({
                "video_id": video_id,
                "segment_id": sid,
                "start": start,
                "end": end,
                "start_sec": _as_float(start),
                "end_sec": _as_float(end),
                "label": segment.get("region_label") or transcript.get("region_label", ""),
                "audio_path": audio_path,
                "audio_abspath": str(Path(root) / audio_path) if audio_path else None,
                "review_status": _initial_status(transcript),
                "status": _corpus_status(transcript.get("vote_status")),
                "quality_check_status": (
                    "pending" if audio_quality_flags else "not_required"
                ),
                "quality_flags": audio_quality_flags,
                "normalization_flags": transcript_normalization_flags,
                "speaker_turns": segment.get("speaker_turns", transcript.get("speaker_turns", [])),
            })
            if clip["start_sec"] is not None and clip["end_sec"] is not None:
                clip["duration_sec"] = clip["end_sec"] - clip["start_sec"]
            included_ids.add(sid)
            clips.append(clip)

    return sorted(
        clips,
        key=lambda c: (
            c["start_sec"] if c.get("start_sec") is not None else float("inf"),
            c["segment_id"],
        ),
    )


def _as_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# Current decisions and progress
# --------------------------------------------------------------------------- #
def latest_decisions(
    clips: Sequence[Dict[str, Any]],
    video_id: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Build the current decision lookup from the CSV-loaded clips.

    The function name is retained to minimize changes in the review app.
    There is no historical decision log in the CSV-only design.
    """
    return {
        clip["segment_id"]: clip
        for clip in clips
        if video_id is None or clip.get("video_id") == video_id
    }


def status_of(decision: Optional[Dict[str, Any]]) -> str:
    if decision is None:
        return "pending"
    status = decision.get("review_status", decision.get("status", "pending"))
    if status == "deleted":
        return "deleted"
    return status if status in STATUSES else "pending"


def progress(
    clips: Sequence[Dict[str, Any]],
    decisions: Dict[str, Dict[str, Any]],
) -> Dict[str, int]:
    counts = {status: 0 for status in STATUSES}

    for clip in clips:
        status = status_of(decisions.get(clip["segment_id"]))
        if status != "deleted":
            counts[status] += 1

    counts["total"] = sum(counts.values())
    return counts


def update_review(
    video_id: str,
    segment_id: str,
    status: str,
    final_transcript: Optional[str] = None,
    label: Optional[str] = None,
    quality: Optional[str] = None,
    changed_by: Optional[str] = None,
    start: Optional[float] = None,
    end: Optional[float] = None,
    snr: Optional[float] = None,
    audio_file: Optional[str] = None,
    metadata_dir: Path = METADATA_DIR,
) -> None:
    """Update one segment's annotation fields directly in its CSV row."""
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")

    if status in ("accepted", "corrected") and not clean_text(final_transcript):
        raise ValueError("An accepted or corrected clip needs a final transcript.")
    reviewer = clean_text(changed_by)
    if not reviewer:
        raise ValueError("Enter your name before saving a review change.")
    if start is not None and end is not None and float(end) <= float(start):
        raise ValueError("Segment end must be later than segment start.")

    path = csv_path(video_id, metadata_dir)
    if not path.exists():
        ensure_csv(video_id, metadata_dir)

    rows = _read_csv(path)
    found = False

    for row in rows:
        if row.get("segment_id") == segment_id:
            before = {
                "status": row.get("status", "difficult"),
                "review_status": row.get("review_status", row.get("status", "pending")),
                "final_transcript": row.get("final_transcript", ""),
                "human_reviewed_by": row.get("human_reviewed_by", ""),
                "label": row.get("label", ""),
                "quality": row.get("quality", ""),
                "snr": row.get("snr", ""),
                "audio_file": row.get("audio_file", ""),
            }
            before.update({
                key: row.get(key, "")
                for key in ("start", "end")
            })
            row["review_status"] = status
            if status in ("accepted", "corrected"):
                row["status"] = "accepted"
            elif status == "rejected":
                row["status"] = "difficult"
            elif status == "pending":
                row["status"] = row.get("automatic_status") or "human_choice"

            if final_transcript is not None:
                cleaned_final = clean_text(final_transcript) or ""
                if cleaned_final != clean_text(row.get("final_transcript")):
                    row["gemma_msa_text"] = ""
                    row["gemma_msa_model"] = ""
                    row["gemma_punctuated_text"] = ""
                    row["gemma_punctuated_model"] = ""
                row["final_transcript"] = cleaned_final
            row["human_reviewed_by"] = (
                reviewer if status in ("accepted", "corrected") else ""
            )

            if label is not None:
                row["label"] = label

            if quality is not None:
                row["quality"] = quality
            if start is not None:
                row["start"] = round(float(start), 3)
            if end is not None:
                row["end"] = round(float(end), 3)
            if snr is not None:
                row["snr"] = round(float(snr), 2)
            if audio_file is not None:
                row["audio_file"] = audio_file

            after = {
                "status": row.get("status", "difficult"),
                "review_status": row.get("review_status", "pending"),
                "final_transcript": row.get("final_transcript", ""),
                "human_reviewed_by": row.get("human_reviewed_by", ""),
                "label": row.get("label", ""),
                "quality": row.get("quality", ""),
                "snr": row.get("snr", ""),
                "audio_file": row.get("audio_file", ""),
                "start": row.get("start", ""),
                "end": row.get("end", ""),
            }
            if before != after:
                stamp = datetime.now(timezone.utc).isoformat()
                try:
                    history = json.loads(row.get("change_log") or "[]")
                except (TypeError, json.JSONDecodeError):
                    history = []
                history.append({
                    "changed_at": stamp,
                    "changed_by": reviewer,
                    "before": before,
                    "after": after,
                })
                row["changed_by"] = reviewer
                row["changed_at"] = stamp
                row["change_log"] = json.dumps(history, ensure_ascii=False)

            found = True
            break

    if not found:
        raise KeyError(f"Segment {segment_id} was not found in {path.name}")

    _write_csv(path, rows)


def save_quality_check(
    video_id: str,
    segment_id: str,
    status: str,
    quality: Optional[str],
    reviewer: str,
    metadata_dir: Path = METADATA_DIR,
) -> None:
    """Record an audio-quality check without changing transcript review state."""
    if status not in ("pending", "checked"):
        raise ValueError("Quality check status must be 'pending' or 'checked'.")
    reviewer = clean_text(reviewer)
    if not reviewer:
        raise ValueError("Enter your name before saving a quality check.")

    path = csv_path(video_id, metadata_dir)
    if not path.exists():
        ensure_csv(video_id, metadata_dir)
    rows = _read_csv(path)
    for row in rows:
        if row.get("segment_id") != segment_id:
            continue
        before = {
            "quality": row.get("quality", ""),
            "quality_check_status": row.get("quality_check_status", "pending"),
        }
        if quality is not None:
            row["quality"] = clean_text(quality) or ""
        row["quality_check_status"] = status
        row["quality_checked_by"] = reviewer if status == "checked" else ""
        row["quality_checked_at"] = (
            datetime.now(timezone.utc).isoformat() if status == "checked" else ""
        )
        after = {
            "quality": row.get("quality", ""),
            "quality_check_status": row["quality_check_status"],
        }
        stamp = datetime.now(timezone.utc).isoformat()
        try:
            history = json.loads(row.get("change_log") or "[]")
        except (TypeError, json.JSONDecodeError):
            history = []
        history.append({
            "changed_at": stamp,
            "changed_by": reviewer,
            "operation": "quality_check",
            "before": before,
            "after": after,
        })
        row["change_log"] = json.dumps(history, ensure_ascii=False)
        _write_csv(path, rows)
        return
    raise KeyError(f"Segment {segment_id} was not found in {path.name}")


def _save_gemma_segment_field(
    video_id: str,
    segment_id: str,
    text_column: str,
    model_column: str,
    text_value: str,
    model_id: str,
    empty_error: str,
    metadata_dir: Path = METADATA_DIR,
) -> None:
    """Persist a Gemma-generated text output on a segment row, creating one if untouched."""
    cleaned = clean_text(text_value)
    if not cleaned:
        raise ValueError(empty_error)
    path = csv_path(video_id, metadata_dir)
    rows = _read_csv(path) if path.exists() else []
    for row in rows:
        if row.get("segment_id") != segment_id:
            continue
        row[text_column] = cleaned
        row[model_column] = model_id
        _write_csv(path, rows)
        return

    # Untouched segments are intentionally omitted from the review CSV. Create
    # a lightweight pending row so their Gemma result still persists across CSV
    # refreshes without implying that transcript review was completed.
    transcripts_path = Path(metadata_dir) / f"{video_id}_transcripts.json"
    segments_path = Path(metadata_dir) / f"{video_id}_segments.json"
    transcripts = _load_json(transcripts_path) if transcripts_path.exists() else []
    segments = _load_json(segments_path) if segments_path.exists() else []
    transcript = next((item for item in transcripts if item.get("segment_id") == segment_id), {})
    segment = next((item for item in segments if item.get("segment_id") == segment_id), {})
    if not transcript and not segment:
        raise KeyError(f"Segment {segment_id} was not found in {path.name} or its metadata JSON")

    start = segment.get("start_sec", transcript.get("start_sec", ""))
    end = segment.get("end_sec", transcript.get("end_sec", ""))
    row = {column: "" for column in CSV_COLUMNS}
    row.update({
        "start": start,
        "end": end,
        "label": segment.get("region_label", transcript.get("region_label", "")),
        "segment_id": segment_id,
        "source_file": segment.get("source_file") or transcript.get("source_file", ""),
        "audio_file": segment.get("audio_path", transcript.get("audio_path", "")),
        "status": "pending",
        "review_status": "pending",
        "automatic_status": "pending",
        "quality_check_status": "not_required",
        text_column: cleaned,
        model_column: model_id,
    })
    rows.append(row)
    _write_csv(path, rows)


def save_msa_mapping(
    video_id: str,
    segment_id: str,
    msa_text: str,
    model_id: str,
    metadata_dir: Path = METADATA_DIR,
) -> None:
    """Store an MSA suggestion for any saved segment, regardless of review status."""
    _save_gemma_segment_field(
        video_id=video_id,
        segment_id=segment_id,
        text_column="gemma_msa_text",
        model_column="gemma_msa_model",
        text_value=msa_text,
        model_id=model_id,
        empty_error="Gemma returned an empty MSA suggestion; nothing was saved.",
        metadata_dir=metadata_dir,
    )


def save_punctuation(
    video_id: str,
    segment_id: str,
    punctuated_text: str,
    model_id: str,
    metadata_dir: Path = METADATA_DIR,
) -> None:
    """Store a punctuated transcript for any saved segment, regardless of review status."""
    _save_gemma_segment_field(
        video_id=video_id,
        segment_id=segment_id,
        text_column="gemma_punctuated_text",
        model_column="gemma_punctuated_model",
        text_value=punctuated_text,
        model_id=model_id,
        empty_error="Gemma returned an empty punctuated transcript; nothing was saved.",
        metadata_dir=metadata_dir,
    )


def save_asr_results(
    video_id: str,
    segment_id: str,
    results: Dict[str, Any],
    reviewer: str,
    metadata_dir: Path = METADATA_DIR,
) -> None:
    """Save model transcripts for a segment without changing its review decision."""
    reviewer = clean_text(reviewer)
    if not reviewer:
        raise ValueError("Enter your name before saving ASR results.")

    field_map = {
        "asr_a_text": "model_A_transcript",
        "asr_a_language": "model_A_language",
        "asr_b_text": "model_B_transcript",
        "asr_b_language": "model_B_language",
        "asr_c_text": "model_C_transcript",
        "asr_c_language": "model_C_language",
        "asr_d_text": "model_D_transcript",
        "asr_d_language": "model_D_language",
        "asr_d_engine": "model_D_engine",
        "asr_e_text": "model_E_transcript",
        "asr_e_language": "model_E_language",
        "asr_e_engine": "model_E_engine",
        "asr_f_text": "model_F_transcript",
        "asr_f_language": "model_F_language",
        "asr_f_engine": "model_F_engine",
    }
    updates = {
        target: clean_text(results[source]) or ""
        for source, target in field_map.items()
        if source in results
    }
    if not updates:
        raise ValueError("No model transcript fields were provided.")

    path = csv_path(video_id, metadata_dir)
    if not path.exists():
        raise FileNotFoundError(f"Review CSV not found: {path}")

    rows = _read_csv(path)
    for row in rows:
        if row.get("segment_id") != segment_id:
            continue

        before = {field: row.get(field, "") for field in updates}
        row.update(updates)
        after = {field: row.get(field, "") for field in updates}
        vote = _refresh_vote_fields(row)
        row["automatic_status"] = _corpus_status(vote["vote_status"])
        prior_review_status = row.get("review_status") or "pending"
        has_human_decision = (
            prior_review_status in ("corrected", "rejected")
            or (
                prior_review_status == "accepted"
                and bool(row.get("human_reviewed_by"))
            )
        )
        if not has_human_decision:
            row["status"] = row["automatic_status"]
            row["review_status"] = _initial_status({"vote_status": vote["vote_status"]})
            row["final_transcript"] = vote["vote_text"]
        stamp = datetime.now(timezone.utc).isoformat()
        try:
            history = json.loads(row.get("change_log") or "[]")
        except (TypeError, json.JSONDecodeError):
            history = []
        history.append({
            "changed_at": stamp,
            "changed_by": reviewer,
            "operation": "asr_refresh",
            "before": before,
            "after": after,
        })
        row["changed_by"] = reviewer
        row["changed_at"] = stamp
        row["change_log"] = json.dumps(history, ensure_ascii=False)
        _write_csv(path, rows)
        return

    raise KeyError(f"Segment {segment_id} was not found in {path.name}")


def save_speaker_turns(
    video_id: str,
    segment_id: str,
    speaker_turns: Sequence[Dict[str, Any]],
    reviewer: str,
    metadata_dir: Path = METADATA_DIR,
) -> None:
    """Save human-corrected speaker turns without changing transcript review status."""
    reviewer = clean_text(reviewer)
    if not reviewer:
        raise ValueError("Enter your name before saving speaker-turn corrections.")

    normalized = []
    for source in speaker_turns:
        start = round(float(source.get("start_sec", 0.0)), 3)
        end = round(float(source.get("end_sec", 0.0)), 3)
        if end < start:
            raise ValueError("Speaker-turn end time cannot precede its start time.")
        normalized.append({
            "turn_id": clean_text(source.get("turn_id")) or "",
            "start_sec": start,
            "end_sec": end,
            "start_in_clip_sec": round(float(source.get("start_in_clip_sec", 0.0)), 3),
            "end_in_clip_sec": round(float(source.get("end_in_clip_sec", 0.0)), 3),
            "speaker_id": clean_text(source.get("speaker_id")) or "unknown",
            "text": clean_text(source.get("text")) or "",
            "overlaps_other_speaker": bool(source.get("overlaps_other_speaker", False)),
            "transcription_engine": clean_text(source.get("transcription_engine")) or "",
            "transcription_language": clean_text(source.get("transcription_language")) or "",
            "transcription_error": clean_text(source.get("transcription_error")) or "",
        })

    path = csv_path(video_id, metadata_dir)
    rows = _read_csv(path)
    for row in rows:
        if row.get("segment_id") != segment_id:
            continue
        before = row.get("speaker_turns_json", "")
        row["speaker_turns_json"] = json.dumps(normalized, ensure_ascii=False)
        row["speaker_reviewed_by"] = reviewer
        stamp = datetime.now(timezone.utc).isoformat()
        try:
            history = json.loads(row.get("change_log") or "[]")
        except (TypeError, json.JSONDecodeError):
            history = []
        history.append({
            "changed_at": stamp,
            "changed_by": reviewer,
            "operation": "speaker_turn_review",
            "before": {"speaker_turns_json": before},
            "after": {"speaker_turns_json": row["speaker_turns_json"]},
        })
        row["changed_by"] = reviewer
        row["changed_at"] = stamp
        row["change_log"] = json.dumps(history, ensure_ascii=False)
        _write_csv(path, rows)
        return
    raise KeyError(f"Segment {segment_id} was not found in {path.name}")


def save_generated_speaker_turns(
    video_id: str,
    turns_by_segment: Dict[str, Sequence[Dict[str, Any]]],
    metadata_dir: Path = METADATA_DIR,
) -> None:
    """Refresh machine-generated speaker turns without marking them human-reviewed."""
    path = csv_path(video_id, metadata_dir)
    rows = _read_csv(path)
    found = set()
    for row in rows:
        segment_id = row.get("segment_id")
        if segment_id not in turns_by_segment:
            continue
        row["speaker_turns_json"] = json.dumps(
            list(turns_by_segment[segment_id]), ensure_ascii=False
        )
        found.add(segment_id)
    if found:
        _write_csv(path, rows)


def _manual_id(video_id: str, rows: Sequence[Dict[str, str]]) -> str:
    """Allocate a stable-looking ID that cannot collide with generated IDs."""
    existing = {row.get("segment_id", "") for row in rows}
    index = 1
    while f"{video_id}_manual_{index:04d}" in existing:
        index += 1
    return f"{video_id}_manual_{index:04d}"


def _append_manual_row(
    video_id: str,
    rows: List[Dict[str, str]],
    start: float,
    end: float,
    label: str,
    quality: str,
    reviewer: str,
    operation: str,
    snr: Optional[float] = None,
) -> str:
    sid = _manual_id(video_id, rows)
    stamp = datetime.now(timezone.utc).isoformat()
    event = {
        "changed_at": stamp,
        "changed_by": reviewer,
        "operation": operation,
        "before": None,
        "after": {
            "start": round(float(start), 3),
            "end": round(float(end), 3),
            "label": label,
            "quality": quality,
            "snr": round(float(snr), 2) if snr is not None else "",
            "status": "pending",
        },
    }
    rows.append({
        "start": round(float(start), 3),
        "end": round(float(end), 3),
        "label": label,
        "snr": round(float(snr), 2) if snr is not None else "",
        "quality": quality or (
            "clean" if snr is not None and float(snr) >= SNR_CLEAN_THRESHOLD_DB
            else "noisy" if snr is not None else ""
        ),
        "model_A_transcript": "",
        "model_B_transcript": "",
        "model_C_transcript": "",
        "model_D_transcript": "",
        "model_E_transcript": "",
        "model_F_transcript": "",
        "final_transcript": "",
        "status": "human_choice",
        "review_status": "pending",
        "automatic_status": "human_choice",
        "segment_id": sid,
        "changed_by": reviewer,
        "changed_at": stamp,
        "change_log": json.dumps([event], ensure_ascii=False),
    })
    return sid


def add_segment(
    video_id: str,
    start: float,
    end: float,
    reviewer: str,
    label: str = "speech",
    quality: str = "",
    snr: Optional[float] = None,
    metadata_dir: Path = METADATA_DIR,
) -> str:
    """Add a manually timed segment to the per-video CSV."""
    reviewer = clean_text(reviewer)
    if not reviewer:
        raise ValueError("Enter your name before changing segment structure.")
    if label not in ("speech", "music", "mixed"):
        raise ValueError("Segment label must be speech, music, or mixed.")
    if float(start) < 0 or float(end) <= float(start):
        raise ValueError("Segment times must satisfy 0 <= start < end.")
    path = csv_path(video_id, metadata_dir)
    if not path.exists():
        ensure_csv(video_id, metadata_dir)
    rows = _read_csv(path)
    sid = _append_manual_row(video_id, rows, start, end, label, quality, reviewer, "add", snr)
    _write_csv(path, rows)
    return sid


def delete_segment(
    video_id: str,
    segment_id: str,
    reviewer: str,
    metadata_dir: Path = METADATA_DIR,
) -> None:
    """Mark a segment deleted while retaining its row and audit trail."""
    reviewer = clean_text(reviewer)
    if not reviewer:
        raise ValueError("Enter your name before changing segment structure.")
    path = csv_path(video_id, metadata_dir)
    rows = _read_csv(path)
    for row in rows:
        if row.get("segment_id") == segment_id:
            if row.get("status") == "deleted":
                return
            before = {key: row.get(key, "") for key in ("start", "end", "label", "status", "review_status")}
            row["status"] = "deleted"
            row["review_status"] = "deleted"
            stamp = datetime.now(timezone.utc).isoformat()
            try:
                history = json.loads(row.get("change_log") or "[]")
            except (TypeError, json.JSONDecodeError):
                history = []
            history.append({"changed_at": stamp, "changed_by": reviewer,
                            "operation": "delete", "before": before,
                            "after": {**before, "status": "deleted", "review_status": "deleted"}})
            row["changed_by"] = reviewer
            row["changed_at"] = stamp
            row["change_log"] = json.dumps(history, ensure_ascii=False)
            _write_csv(path, rows)
            return
    raise KeyError(f"Segment {segment_id} was not found in {path.name}")


def split_segment(
    video_id: str,
    segment_id: str,
    split_at: float,
    reviewer: str,
    metadata_dir: Path = METADATA_DIR,
    snrs: Optional[Sequence[Optional[float]]] = None,
) -> List[str]:
    """Replace one active row with two manually timed child rows."""
    path = csv_path(video_id, metadata_dir)
    rows = _read_csv(path)
    row = next((r for r in rows if r.get("segment_id") == segment_id), None)
    if row is None:
        raise KeyError(f"Segment {segment_id} was not found in {path.name}")
    start, end = float(row["start"]), float(row["end"])
    split_at = float(split_at)
    if not start < split_at < end:
        raise ValueError("Split point must be inside the segment.")
    reviewer = clean_text(reviewer)
    if not reviewer:
        raise ValueError("Enter your name before changing segment structure.")
    child_snrs = list(snrs or [None, None])
    if len(child_snrs) != 2:
        raise ValueError("A split needs one SNR value for each new segment.")
    label, quality = row.get("label") or "speech", row.get("quality") or ""
    delete_segment(video_id, segment_id, reviewer, metadata_dir)
    rows = _read_csv(path)
    first = _append_manual_row(video_id, rows, start, split_at, label, quality, reviewer, f"split_from:{segment_id}", child_snrs[0])
    second = _append_manual_row(video_id, rows, split_at, end, label, quality, reviewer, f"split_from:{segment_id}", child_snrs[1])
    _write_csv(path, rows)
    return [first, second]


def merge_segments(
    video_id: str,
    segment_ids: Sequence[str],
    reviewer: str,
    metadata_dir: Path = METADATA_DIR,
    snr: Optional[float] = None,
) -> str:
    """Replace two selected active segments with one manually merged row."""
    if len(segment_ids) != 2 or segment_ids[0] == segment_ids[1]:
        raise ValueError("Choose exactly two different segments to merge.")
    path = csv_path(video_id, metadata_dir)
    rows = _read_csv(path)
    chosen = [next((r for r in rows if r.get("segment_id") == sid), None) for sid in segment_ids]
    if any(row is None for row in chosen):
        raise KeyError("One of the selected segments is missing from the CSV.")
    if any(row.get("status") == "deleted" for row in chosen):
        raise ValueError("Deleted segments cannot be merged.")
    reviewer = clean_text(reviewer)
    if not reviewer:
        raise ValueError("Enter your name before changing segment structure.")
    ordered = sorted(chosen, key=lambda r: float(r["start"]))
    start = float(ordered[0]["start"])
    end = max(float(row["end"]) for row in ordered)
    label = ordered[0].get("label") or "speech"
    quality = ordered[0].get("quality") or ""
    for row in ordered:
        delete_segment(video_id, row["segment_id"], reviewer, metadata_dir)
    rows = _read_csv(path)
    sid = _append_manual_row(video_id, rows, start, end, label, quality, reviewer,
                             f"merge:{segment_ids[0]}+{segment_ids[1]}", snr)
    _write_csv(path, rows)
    return sid


# --------------------------------------------------------------------------- #
# Review queue
# --------------------------------------------------------------------------- #
def build_queue(
    clips: Sequence[Dict[str, Any]],
    decisions: Dict[str, Dict[str, Any]],
    labels: Optional[Sequence[str]] = None,
    statuses: Optional[Sequence[str]] = ("pending",),
    order: str = "priority",
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """
    Filter clips by vote status and CSV review status.

    order:
        priority  - insufficient models and unresolved votes first
        recording - segment ID order
        random    - deterministic shuffle
    """
    selected = []

    for clip in clips:
        vote_status = clip.get("vote_status") or "insufficient_models"

        if status_of(decisions.get(clip["segment_id"])) == "deleted":
            continue

        if labels is not None and vote_status not in labels:
            continue

        if statuses is not None:
            current_status = status_of(decisions.get(clip["segment_id"]))
            if current_status not in statuses:
                continue

        selected.append(clip)

    if order == "recording":
        return sorted(
            selected,
            key=lambda c: (
                c.get("start_sec") if c.get("start_sec") is not None else float("inf"),
                c["segment_id"],
            ),
        )

    if order == "random":
        shuffled = sorted(selected, key=lambda c: c["segment_id"])
        random.Random(seed).shuffle(shuffled)
        return shuffled

    if order != "priority":
        raise ValueError('order must be "priority", "recording" or "random"')

    def priority(clip: Dict[str, Any]):
        vote_status = clip.get("vote_status") or "insufficient_models"
        unresolved = clip.get("vote_unresolved_words") or sum(
            not slot.get("resolved", False) for slot in clip.get("vote_word_slots", [])
        )
        return (
            VOTE_ORDER.get(vote_status, 0),
            -unresolved,
            clip["segment_id"],
        )

    return sorted(selected, key=priority)


def starting_text(
    clip: Dict[str, Any],
    decision: Optional[Dict[str, Any]],
) -> str:
    """Prefer a saved human transcript, then the vote proposal, then Engine A."""
    if decision is not None and decision.get("final_transcript"):
        return decision["final_transcript"]

    return clip.get("vote_text") or clip.get("asr_a_text") or clip.get("asr_b_text") or ""
