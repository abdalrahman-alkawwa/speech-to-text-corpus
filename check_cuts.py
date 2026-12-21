"""CLI wrapper around src/cut_checker.py to audit audio clips for mid-word cuts."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import cut_checker as cc  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit audio clips for mid-word cuts.")
    ap.add_argument("inputs", nargs="+", help="Audio file(s) or folder(s)")
    ap.add_argument(
        "--asr",
        choices=["auto", "faster-whisper", "whisper", "none"],
        default="auto",
        help="Whisper backend for word-boundary evidence, or 'none' for acoustic only.",
    )
    ap.add_argument("--model", default="small", help="Whisper model name (default: small)")
    ap.add_argument("--language", default=None, help="Language code (e.g. ar, en); None = auto")
    ap.add_argument("--no-vad", action="store_true", help="Disable Silero VAD edge check")
    ap.add_argument("--json", dest="json_out", help="Optional JSON report path")
    ap.add_argument("--csv", dest="csv_out", help="Optional CSV report path")
    args = ap.parse_args()

    files = cc.collect_files(args.inputs)
    if not files:
        print("No audio files found.", file=sys.stderr)
        return 1

    vad = None
    if not args.no_vad:
        try:
            vad = cc.EdgeVAD()
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: Silero VAD unavailable ({exc}); continuing without it.", file=sys.stderr)

    timer = None if args.asr == "none" else cc.WordTimer(args.asr, args.model, args.language)
    try:
        records = [cc.check_file(f, timer=timer, vad=vad) for f in files]
    finally:
        if timer is not None:
            timer.release()
        if vad is not None:
            vad.release()

    for r in records:
        risk_str = "-" if r["risk"] is None else f"{r['risk']:.2f}"
        print(f"{r['verdict']:<6} {risk_str:>4}  {r['file']}")

    if args.json_out:
        Path(args.json_out).write_bytes(cc.to_json_bytes(records))
    if args.csv_out:
        Path(args.csv_out).write_bytes(cc.to_csv_bytes(records))
    return 0


if __name__ == "__main__":
    sys.exit(main())
