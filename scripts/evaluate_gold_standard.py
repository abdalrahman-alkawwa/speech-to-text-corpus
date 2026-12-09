#!/usr/bin/env python3
"""Compare per-segment ASR output and automatic triage with final transcripts.

By default, ``final_transcript`` in the review CSV is used as the reference.
An optional separate gold CSV can be supplied when needed.

The evaluator is deliberately read-only: it never modifies project metadata or the source CSVs.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


MODEL_COLUMNS = {
    "A": "model_A_transcript",
    "B": "model_B_transcript",
    "C": "model_C_transcript",
    "D": "model_D_transcript",
    "E": "model_E_transcript",
    "F": "model_F_transcript",
}
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return [dict(row) for row in reader]


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def clean_text(value: object) -> str:
    return " ".join(str(value or "").split())


def normalize(text: str, mode: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(ARABIC_DIGITS)
    if mode == "project":
        # Match the app's Arabic normalization. This deliberately treats spelling
        # variants such as ة/ه and أ/ا as equivalent, so strict is the default.
        from src.normalizer import normalize_arabic
        return clean_text(normalize_arabic(text) or "").lower()
    if mode == "strict":
        text = DIACRITICS.sub("", text).replace("ـ", "")
        text = "".join(ch.lower() if ch.isascii() else ch for ch in text)
        # Ignore punctuation and symbols, while retaining Arabic letter differences.
        text = "".join(ch if unicodedata.category(ch)[0] in "LNM" else " " for ch in text)
    return clean_text(text)


def edit_counts(reference: Sequence[str], hypothesis: Sequence[str]) -> Tuple[int, int, int, int]:
    """Return total Levenshtein edits, substitutions, deletions and insertions."""
    rows = len(reference) + 1
    cols = len(hypothesis) + 1
    cost = [[0] * cols for _ in range(rows)]
    back = [[""] * cols for _ in range(rows)]
    for i in range(1, rows):
        cost[i][0], back[i][0] = i, "D"
    for j in range(1, cols):
        cost[0][j], back[0][j] = j, "I"
    for i in range(1, rows):
        for j in range(1, cols):
            same = reference[i - 1] == hypothesis[j - 1]
            options = [
                (cost[i - 1][j - 1] + (0 if same else 1), "M" if same else "S"),
                (cost[i - 1][j] + 1, "D"),
                (cost[i][j - 1] + 1, "I"),
            ]
            cost[i][j], back[i][j] = min(options, key=lambda item: item[0])
    substitutions = deletions = insertions = 0
    i, j = len(reference), len(hypothesis)
    while i or j:
        op = back[i][j]
        if op == "S":
            substitutions += 1
            i -= 1
            j -= 1
        elif op == "D":
            deletions += 1
            i -= 1
        elif op == "I":
            insertions += 1
            j -= 1
        else:
            i -= 1
            j -= 1
    return cost[-1][-1], substitutions, deletions, insertions


def text_metrics(gold: str, hypothesis: str) -> Dict[str, object]:
    ref_words, hyp_words = gold.split(), hypothesis.split()
    errors, subs, dels, ins = edit_counts(ref_words, hyp_words)
    char_errors = edit_counts(list(gold.replace(" ", "")), list(hypothesis.replace(" ", "")))[0]
    ref_chars = len(gold.replace(" ", ""))
    return {
        "reference_words": len(ref_words),
        "hypothesis_words": len(hyp_words),
        "word_errors": errors,
        "wer": errors / len(ref_words) if ref_words else None,
        "cer": char_errors / ref_chars if ref_chars else None,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "exact_match": errors == 0,
    }


def make_template(review_path: Path, output_path: Path) -> int:
    if output_path.exists():
        raise ValueError(f"Refusing to overwrite existing gold/template file: {output_path}")
    review_rows = read_csv(review_path)
    if not review_rows or "segment_id" not in review_rows[0]:
        raise ValueError("Review CSV must contain a segment_id column.")
    fields = ["segment_id", "start", "end", "label", "audio_file", "gold_transcript"]
    template = []
    for row in review_rows:
        template.append({key: row.get(key, "") for key in fields})
    write_csv(output_path, template, fields)
    print(f"Created gold transcript template: {output_path}")
    print("Fill in gold_transcript for each segment you have human-reviewed, then run again with --gold-csv.")
    return len(template)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate per-segment model transcripts and triage against human gold text.")
    parser.add_argument("--review-csv", required=True, type=Path,
                        help="App review CSV containing segment_id, model transcripts and automatic_status.")
    parser.add_argument("--gold-csv", type=Path,
                        help="Optional separate CSV with segment_id and gold transcript columns; defaults to the review CSV.")
    parser.add_argument("--gold-column", default="final_transcript",
                        help="Reference text column (default: final_transcript).")
    parser.add_argument("--transcripts-json", type=Path,
                        help="Optional pipeline transcripts JSON, used to add triage reasons (inferred beside review CSV when present).")
    parser.add_argument("--make-template", action="store_true", help="Create an editable gold CSV template from the review CSV, then exit.")
    parser.add_argument("--template-output", type=Path, help="Optional output path for the template.")
    parser.add_argument("--output-dir", type=Path, help="Where to write results (default: next to the review CSV).")
    parser.add_argument("--normalization", choices=("strict", "project", "none"), default="strict",
                        help="strict ignores punctuation/diacritics but preserves Arabic letter distinctions; project uses app normalization; none keeps punctuation (default: strict).")
    args = parser.parse_args(argv)

    try:
        if args.make_template:
            destination = args.template_output or args.review_csv.with_name(args.review_csv.stem + "_gold_template.csv")
            make_template(args.review_csv, destination)
            return 0
        review_rows = read_csv(args.review_csv)
        gold_path = args.gold_csv or args.review_csv
        gold_rows = read_csv(gold_path)
        json_path = args.transcripts_json
        if json_path is None:
            inferred_stem = args.review_csv.stem[:-7] if args.review_csv.stem.endswith("_review") else args.review_csv.stem
            inferred = args.review_csv.with_name(inferred_stem + "_transcripts.json")
            json_path = inferred if inferred.exists() else None
        triage_details: Dict[str, Dict[str, object]] = {}
        if json_path is not None:
            with json_path.open("r", encoding="utf-8") as handle:
                for record in json.load(handle):
                    sid = clean_text(record.get("segment_id"))
                    if sid:
                        triage_details[sid] = record
        if not review_rows:
            raise ValueError("Review CSV has no segment rows.")
        required = {"segment_id"}
        missing = required - set(review_rows[0])
        if missing:
            raise ValueError(f"Review CSV is missing required column(s): {', '.join(sorted(missing))}")
        review_ids = [clean_text(row.get("segment_id")) for row in review_rows]
        review_ids = [sid for sid in review_ids if sid]
        if len(review_ids) != len(set(review_ids)):
            raise ValueError("Review CSV contains duplicate non-empty segment_id values.")
        if not gold_rows:
            raise ValueError("Gold CSV has no rows.")
        missing = {"segment_id", args.gold_column} - set(gold_rows[0])
        if missing:
            raise ValueError(f"Gold CSV is missing required column(s): {', '.join(sorted(missing))}")

        gold_by_id: Dict[str, str] = {}
        for row in gold_rows:
            sid = clean_text(row.get("segment_id"))
            text = clean_text(row.get(args.gold_column))
            if sid and text:
                if sid in gold_by_id:
                    raise ValueError(f"Duplicate gold transcript for segment_id {sid!r}.")
                gold_by_id[sid] = text
        if not gold_by_id:
            raise ValueError(f"No non-empty reference values found in column {args.gold_column!r}.")

        out_dir = args.output_dir or args.review_csv.parent
        stem = args.review_csv.stem.replace("_review", "")
        per_segment: List[Dict[str, object]] = []
        aggregate = {key: {"segments": 0, "reference_words": 0, "word_errors": 0, "char_errors": 0,
                           "reference_chars": 0, "substitutions": 0, "deletions": 0, "insertions": 0,
                           "segment_wer_sum": 0.0, "exact_segments": 0}
                     for key in MODEL_COLUMNS}
        triage = {label: {"segments": 0, "model_B_exact": 0, "model_B_wrong": 0, "model_B_missing": 0}
                  for label in ("accepted", "human_choice", "difficult", "pending", "other")}
        matched = 0
        ignored_empty = 0

        for row in review_rows:
            sid = clean_text(row.get("segment_id"))
            gold_raw = gold_by_id.get(sid)
            if not gold_raw:
                continue
            matched += 1
            gold = normalize(gold_raw, args.normalization)
            if not gold:
                ignored_empty += 1
                continue
            details = triage_details.get(sid, {})
            # `status` is a mutable workflow field. It can become "accepted" after
            # a human correction, so it must never stand in for the original triage.
            automatic_status = clean_text(row.get("automatic_status"))
            if not automatic_status:
                automatic_status = {"accepted": "accepted", "review_needed": "human_choice"}.get(
                    clean_text(details.get("triage_label")), clean_text(details.get("triage_label"))
                )
            result: Dict[str, object] = {
                "segment_id": sid,
                "start": row.get("start", ""),
                "end": row.get("end", ""),
                "label": row.get("label", ""),
                "automatic_status": automatic_status,
                "review_status": row.get("review_status", ""),
                "triage_reasons": json.dumps(details.get("triage_reasons", []), ensure_ascii=False),
                "gold_transcript": gold_raw,
            }
            model_b_exact: Optional[bool] = None
            for model, column in MODEL_COLUMNS.items():
                hypothesis_raw = clean_text(row.get(column))
                prefix = f"model_{model}"
                result[f"{prefix}_transcript"] = hypothesis_raw
                if not hypothesis_raw:
                    result[f"{prefix}_wer"] = ""
                    result[f"{prefix}_cer"] = ""
                    result[f"{prefix}_substitutions"] = ""
                    result[f"{prefix}_deletions"] = ""
                    result[f"{prefix}_insertions"] = ""
                    result[f"{prefix}_exact"] = ""
                    if model == "B":
                        model_b_exact = None
                    continue
                hypothesis = normalize(hypothesis_raw, args.normalization)
                metrics = text_metrics(gold, hypothesis)
                result[f"{prefix}_wer"] = metrics["wer"]
                result[f"{prefix}_cer"] = metrics["cer"]
                result[f"{prefix}_substitutions"] = metrics["substitutions"]
                result[f"{prefix}_deletions"] = metrics["deletions"]
                result[f"{prefix}_insertions"] = metrics["insertions"]
                result[f"{prefix}_exact"] = metrics["exact_match"]
                agg = aggregate[model]
                agg["segments"] += 1
                agg["reference_words"] += int(metrics["reference_words"])
                agg["word_errors"] += int(metrics["word_errors"])
                agg["char_errors"] += edit_counts(list(gold.replace(" ", "")), list(hypothesis.replace(" ", "")))[0]
                agg["reference_chars"] += len(gold.replace(" ", ""))
                agg["substitutions"] += int(metrics["substitutions"])
                agg["deletions"] += int(metrics["deletions"])
                agg["insertions"] += int(metrics["insertions"])
                agg["segment_wer_sum"] += float(metrics["wer"] or 0.0)
                agg["exact_segments"] += int(bool(metrics["exact_match"]))
                if model == "B":
                    model_b_exact = bool(metrics["exact_match"])

            label = automatic_status.lower()
            label = label if label in triage else "other"
            triage[label]["segments"] += 1
            if model_b_exact is None:
                triage[label]["model_B_missing"] += 1
            elif model_b_exact:
                triage[label]["model_B_exact"] += 1
            else:
                triage[label]["model_B_wrong"] += 1
            result["model_B_exact_for_triage"] = "" if model_b_exact is None else model_b_exact
            per_segment.append(result)

        if not per_segment:
            raise ValueError("No segments matched. Check segment_id values and that the reference column is filled in.")

        model_summary: List[Dict[str, object]] = []
        for model, counts in aggregate.items():
            if not counts["segments"]:
                continue
            model_summary.append({
                "model": model,
                "segments_scored": counts["segments"],
                "micro_WER": counts["word_errors"] / counts["reference_words"] if counts["reference_words"] else "",
                "mean_segment_WER": counts["segment_wer_sum"] / counts["segments"],
                "micro_CER": counts["char_errors"] / counts["reference_chars"] if counts["reference_chars"] else "",
                "substitutions": counts["substitutions"],
                "deletions": counts["deletions"],
                "insertions": counts["insertions"],
                "exact_segments": counts["exact_segments"],
                "exact_segment_rate": counts["exact_segments"] / counts["segments"],
            })

        for label, counts in triage.items():
            total = counts["segments"]
            scored = counts["model_B_exact"] + counts["model_B_wrong"]
            counts["model_B_scored"] = scored
            counts["model_B_exact_rate"] = counts["model_B_exact"] / scored if scored else None
        accepted = triage["accepted"]
        nonaccepted = sum(triage[label]["segments"] for label in ("human_choice", "difficult", "pending", "other"))
        nonaccepted_exact = sum(
            triage[label]["model_B_exact"]
            for label in ("human_choice", "difficult", "pending", "other")
        )
        triage_summary = {
            "segments_with_gold": len(per_segment),
            "gold_rows_matched": matched,
            "empty_gold_rows_ignored": ignored_empty,
            "normalization": args.normalization,
            "triage_note": "The app currently accepts using Model B as the default final transcript. This measures Model B exact-match rates by the saved automatic_status; it does not treat multi-model agreement as proof.",
            "accepted_model_B_exact_precision": (
                accepted["model_B_exact"] / (accepted["model_B_exact"] + accepted["model_B_wrong"])
                if accepted["model_B_exact"] + accepted["model_B_wrong"] else None
            ),
            "nonaccepted_segments_with_exact_model_B_transcript": nonaccepted_exact,
            "nonaccepted_model_B_exact_rate": (
                nonaccepted_exact / (nonaccepted - sum(triage[label]["model_B_missing"] for label in ("human_choice", "difficult", "pending", "other")))
                if nonaccepted > sum(triage[label]["model_B_missing"] for label in ("human_choice", "difficult", "pending", "other")) else None
            ),
            "automatic_status_counts": triage,
        }

        per_path = out_dir / f"{stem}_gold_segment_results.csv"
        model_path = out_dir / f"{stem}_gold_model_summary.csv"
        triage_path = out_dir / f"{stem}_gold_triage_summary.json"
        write_csv(per_path, per_segment, list(per_segment[0].keys()))
        write_csv(model_path, model_summary, list(model_summary[0].keys()))
        out_dir.mkdir(parents=True, exist_ok=True)
        triage_path.write_text(json.dumps(triage_summary, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"Scored {len(per_segment)} segments; normalization: {args.normalization}")
        print(f"Model summary: {model_path}")
        print(f"Per-segment errors: {per_path}")
        print(f"Triage assessment: {triage_path}")
        if accepted["model_B_exact"] + accepted["model_B_wrong"]:
            print(f"Accepted segments with exact Model B transcript: {triage_summary['accepted_model_B_exact_precision']:.1%}")
        return 0
    except (OSError, ValueError, csv.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
