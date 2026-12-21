from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from src import transcriber, voter


def _speech_like_signal(duration_sec: float, sr: int = 16000, pause_at_sec: float | None = None) -> np.ndarray:
    t = np.linspace(0.0, duration_sec, int(duration_sec * sr), endpoint=False, dtype=np.float32)
    audio = 0.2 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    if pause_at_sec is not None:
        p0 = max(0, int((pause_at_sec - 0.35) * sr))
        p1 = min(len(audio), int((pause_at_sec + 0.35) * sr))
        audio[p0:p1] = 0.0
    return audio


def test_plan_gemma_chunks_short_audio_is_single():
    audio = _speech_like_signal(25.0)
    chunks = transcriber._plan_gemma_chunks(audio, 16000)
    assert len(chunks) == 1
    assert chunks[0][0] == 0.0
    assert abs(chunks[0][1] - 25.0) < 1e-3
    assert chunks[0][2] is False


def test_plan_gemma_chunks_splits_at_pause_under_30s():
    audio = _speech_like_signal(48.0, pause_at_sec=24.0)
    chunks = transcriber._plan_gemma_chunks(audio, 16000)
    assert len(chunks) == 2
    for start, end, _overlap in chunks:
        assert end - start <= transcriber.GEMMA_MAX_AUDIO_SECONDS
    # Clean pause cut should not overlap
    assert abs(chunks[0][1] - chunks[1][0]) < 1e-6
    assert 23.0 <= chunks[0][1] <= 25.0
    assert chunks[1][2] is False


def test_plan_gemma_chunks_continuous_audio_caps_at_30s():
    audio = _speech_like_signal(65.0, pause_at_sec=None)
    chunks = transcriber._plan_gemma_chunks(audio, 16000)
    assert len(chunks) >= 3
    for start, end, _overlap in chunks:
        assert 0.0 < end - start <= transcriber.GEMMA_MAX_AUDIO_SECONDS


def test_dedupe_boundary_overlap_handles_arabic_normalization():
    acc = ["السلام", "عليكم", "ورحمة", "الله"]
    nxt = ["ورحمه", "الله", "وبركاته"]
    deduped = transcriber._dedupe_boundary_overlap(acc, nxt, language="ar")
    assert deduped == ["وبركاته"]


def test_transcribe_gemma4_chunks_and_aligns_with_voter(tmp_path: Path):
    wav = tmp_path / "long_seg.wav"
    audio = _speech_like_signal(46.0, pause_at_sec=23.0)
    sf.write(str(wav), audio, 16000)

    chunk_outputs = iter([
        "اهلا بكم في البرنامج",
        "اليوم نتحدث عن التعليم",
    ])
    with patch.object(
        transcriber,
        "_transcribe_gemma4_single_clip",
        side_effect=lambda *_a, **_kw: next(chunk_outputs),
    ):
        res = transcriber.transcribe_gemma4(wav, language="ar")

    assert res["asr_c_chunked"] is True
    assert res["asr_c_chunk_count"] == 2
    assert res["asr_c_text"] == "اهلا بكم في البرنامج اليوم نتحدث عن التعليم"

    record = {
        "asr_a_text": "أهلاً بكم في البرنامج اليوم نتحدث عن التعليم",
        "asr_a_language": "ar",
        "asr_b_text": "اهلا بكم في البرنامج اليوم نتحدث عن التعليم",
        "asr_b_language": "ar",
        "asr_c_text": res["asr_c_text"],
        "asr_c_language": "ar",
    }
    vote = voter.vote_record(record)
    assert vote["vote_status"] == "accepted"
    assert vote["vote_unresolved_words"] == 0
