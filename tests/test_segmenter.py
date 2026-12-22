"""
tests/test_segmenter.py
Test suite for Stage 5: Speech Segmentation
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import soundfile as sf
from src.audio_extractor import validate_audio
from src.classifier import (
    compute_frame_energy_db,
    run_silero_vad_chunked,
    classify_frames,
    merge_frames_into_regions
)
from src.segmenter import export_segments, segment_speech_region, SEGMENTS_DIR


def test_segmenter():
    print("=========================================")
    print(" Running Stage 5: Speech Segmenter Tests ")
    print("=========================================\n")

    wav_path = PROJECT_ROOT / "data" / "processed" / "gK017cCH36k.wav"
    assert wav_path.exists(), f"Audio file not found: {wav_path}"

    # Step 1: Generate classified regions for a 60-second slice
    print("[TEST 1] Generating classified regions for 60s slice...")
    audio, sr = sf.read(str(wav_path), start=16000 * 60, frames=16000 * 60, dtype="float32")
    energy_db = compute_frame_energy_db(audio)
    vad_probs = run_silero_vad_chunked(audio, sr)
    frame_labels = classify_frames(energy_db, vad_probs)
    regions = merge_frames_into_regions(frame_labels, sr)
    print(f"  -> {len(regions)} regions ready for segmentation.\n")

    # Step 2: Run segmentation and export up to 5 segments
    print("[TEST 2] Segmenting and exporting clips to data/segments/...")
    # Create test segment slice directly
    manifest = export_segments(
        wav_path=wav_path,
        regions=regions,
        video_id="gK017cCH36k",
        max_segments=5
    )
    assert len(manifest) > 0, "No segments generated!"
    print(f"  -> Generated {len(manifest)} test segments.\n")

    # Step 3: Validate each generated segment
    print("[TEST 3] Validating exported segment WAV files...")
    for rec in manifest:
        seg_file = PROJECT_ROOT / rec["audio_path"]
        assert seg_file.exists(), f"Segment file missing: {seg_file}"

        # Check audio format compliance (16 kHz, mono, PCM_16)
        validation = validate_audio(seg_file)
        assert validation["valid"] is True

        dur = rec["duration_sec"]
        print(f"  • {rec['segment_id']}: {dur:.2f}s | {rec['boundary_method']} | {rec['boundary_check']}")

        # Enforce project duration constraints: 5s to 15s (or close edge)
        assert 3.0 <= dur <= 16.0, f"Segment duration {dur}s outside expected limits!"

    print("\n=========================================")
    print(" ALL SEGMENTATION TESTS PASSED!          ")
    print("=========================================")


def test_segmenter_falls_back_to_acoustic_pause_when_whisper_overlaps_pauses():
    """Whisper DTW alignment often stretches a word's start_sec across the
    preceding silence; real acoustic pauses in [min, max] must still be used."""
    sr = 16000
    total_sec = 45.0
    t = np.arange(int(total_sec * sr), dtype=np.float32) / sr
    audio = (0.1 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    # Insert 0.8s silent pauses at 14.5-15.3s and 29.5-30.3s
    for p_start, p_end in [(14.5, 15.3), (29.5, 30.3)]:
        audio[int(p_start * sr):int(p_end * sr)] = 0.0

    region = {"start_sec": 0.0, "end_sec": total_sec, "label": "speech", "confidence": 0.95}
    # Simulate Whisper stretching post-pause word timestamps across every pause
    word_timestamps = [
        {"text": "w1", "start_sec": 0.0, "end_sec": 14.4, "probability": 0.9},
        {"text": "w2", "start_sec": 14.4, "end_sec": 16.0, "probability": 0.9},
        {"text": "w3", "start_sec": 16.0, "end_sec": 29.4, "probability": 0.9},
        {"text": "w4", "start_sec": 29.4, "end_sec": 31.0, "probability": 0.9},
        {"text": "w5", "start_sec": 31.0, "end_sec": total_sec, "probability": 0.9},
    ]

    segs = segment_speech_region(
        audio,
        sr,
        region,
        min_segment_duration_sec=10.0,
        max_segment_duration_sec=20.0,
        strict_word_boundaries=True,
        word_timestamps=word_timestamps,
    )
    assert len(segs) == 3, f"Expected 3 segments, got {len(segs)}: {segs}"
    for s in segs:
        assert 10.0 <= s["duration_sec"] <= 20.5, f"Out-of-range segment: {s}"


if __name__ == "__main__":
    test_segmenter()
