"""Isolated pyannote worker; run with the optional diarization environment."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--min-speakers", type=int)
    parser.add_argument("--max-speakers", type=int)
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not set in the diarization worker environment.")

    import numpy as np
    import soundfile as sf
    import torch
    from pyannote.audio import Pipeline

    audio, sample_rate = sf.read(args.audio, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    waveform = torch.from_numpy(np.asarray(audio, dtype=np.float32)).unsqueeze(0)

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1", token=token
    )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but the diarization Python environment cannot access it.")
    selected_device = (
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    pipeline.to(torch.device(selected_device))

    kwargs = {}
    if args.min_speakers is not None:
        kwargs["min_speakers"] = args.min_speakers
    if args.max_speakers is not None:
        kwargs["max_speakers"] = args.max_speakers
    output = pipeline(
        {"waveform": waveform, "sample_rate": int(sample_rate)}, **kwargs
    )
    annotation = getattr(output, "speaker_diarization", output)
    turns = []
    for interval, _, speaker in annotation.itertracks(yield_label=True):
        start = max(0.0, float(interval.start))
        end = max(start, float(interval.end))
        if end > start:
            turns.append({
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "speaker_id": str(speaker),
            })
    turns.sort(key=lambda turn: (turn["start_sec"], turn["end_sec"], turn["speaker_id"]))
    result = {
        "model": "pyannote/speaker-diarization-community-1",
        "device": selected_device,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "speakers": sorted({turn["speaker_id"] for turn in turns}),
        "turns": turns,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
