"""Equal-weight, failure-tolerant consensus voting across ASR transcripts."""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.normalizer import normalize_with_flags

METADATA_DIR = PROJECT_ROOT / "metadata"
VOTE_VERSION = "equal_weight_strict_majority_v6_spacing_merge_split"
MIN_MODELS_FOR_ACCEPTANCE = 2
MODEL_FIELDS = tuple(
    (letter.upper(), f"asr_{letter}_text", f"asr_{letter}_language", f"asr_{letter}_engine")
    for letter in "abcdef"
)

_TOKEN_PUNCTUATION = ".,،؛:!?؟…()[]{}<>\"'“”‘’"


def _raw_spelling_votes(
    record: Dict[str, Any], model_order: Sequence[str]
) -> Dict[str, Counter]:
    """Count each model's preferred raw spelling for every normalized word."""
    spelling_votes: Dict[str, Counter] = defaultdict(Counter)
    field_by_model = {
        letter.upper(): (text_field, language_field)
        for letter, text_field, language_field, _engine_field in MODEL_FIELDS
    }
    for model in model_order:
        text_field, language_field = field_by_model[model]
        raw_text = record.get(text_field)
        language = record.get(language_field)
        if not isinstance(raw_text, str):
            continue
        per_model: Dict[str, Counter] = defaultdict(Counter)
        for raw_token in raw_text.split():
            normalized, _flags = normalize_with_flags(raw_token, language=language)
            normalized_tokens = (normalized or "").split()
            # Expansions (for example, numeric strings converted to multiple
            # Arabic words) do not have a one-to-one raw spelling to preserve.
            if len(normalized_tokens) != 1:
                continue
            raw_spelling = raw_token.strip(_TOKEN_PUNCTUATION)
            if raw_spelling:
                per_model[normalized_tokens[0]][raw_spelling] += 1
        # Each engine contributes at most one spelling vote for this normalized
        # word, even if that word occurs more than once in its transcript.
        for normalized_token, forms in per_model.items():
            preferred_form = forms.most_common(1)[0][0]
            spelling_votes[normalized_token][preferred_form] += 1
    return spelling_votes


def _preferred_raw_spelling(token: str, spelling_votes: Dict[str, Counter]) -> str:
    forms = spelling_votes.get(token)
    return forms.most_common(1)[0][0] if forms else token


def _edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, start=1):
        current = [i]
        for j, right in enumerate(b, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (left != right),
            ))
        previous = current
    return previous[-1]


def _align_pair(reference: Sequence[str], candidate: Sequence[str]) -> List[Tuple[Optional[str], Optional[str]]]:
    """Levenshtein alignment, preferring diagonal matches/substitutions on ties."""
    rows, cols = len(reference), len(candidate)
    costs = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows + 1):
        costs[i][0] = i
    for j in range(cols + 1):
        costs[0][j] = j
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            costs[i][j] = min(
                costs[i - 1][j - 1] + (reference[i - 1] != candidate[j - 1]),
                costs[i - 1][j] + 1,
                costs[i][j - 1] + 1,
            )

    aligned: List[Tuple[Optional[str], Optional[str]]] = []
    i, j = rows, cols
    while i or j:
        if i and j and costs[i][j] == costs[i - 1][j - 1] + (reference[i - 1] != candidate[j - 1]):
            aligned.append((reference[i - 1], candidate[j - 1]))
            i -= 1
            j -= 1
        elif i and costs[i][j] == costs[i - 1][j] + 1:
            aligned.append((reference[i - 1], None))
            i -= 1
        else:
            aligned.append((None, candidate[j - 1]))
            j -= 1
    aligned.reverse()
    return aligned


def _distance_ratio(a: Sequence[str], b: Sequence[str]) -> float:
    return _edit_distance(a, b) / max(len(a), len(b), 1)


def _spacing_aligned_sequences(outputs: Dict[str, str]) -> Dict[str, List[str]]:
    """Align exact token split/merge variants across model outputs.

    A pair such as ``قلت لهم`` and ``قلتلهم`` has identical letters but a
    different token boundary. We canonicalize that boundary only for voting,
    and only when another model actually supplies the concatenated form.
    Likewise, detach a leading conjunction و only when another model supplies
    the exact base token, so ``وقلت لهم`` can vote for the same verb phrase
    while retaining a separate vote for the conjunction.
    """
    sequences = {model: text.split() for model, text in outputs.items()}

    # In a cross-model-supported case, isolate the conjunction so the verb can
    # align with outputs that omit it. Do not split every initial و blindly.
    token_sets = {model: set(words) for model, words in sequences.items()}
    for model, words in sequences.items():
        split_words: List[str] = []
        for word in words:
            base = word[1:] if word.startswith("و") and len(word) > 1 else ""
            supported_elsewhere = any(
                other != model and base in other_tokens
                for other, other_tokens in token_sets.items()
            ) if base else False
            if supported_elsewhere:
                split_words.extend(("و", base))
            else:
                split_words.append(word)
        sequences[model] = split_words

    # A two-token form is merged when a different model has the exact joined
    # token. This is a spacing equivalence, not a general Arabic morphology rule.
    token_sets = {model: set(words) for model, words in sequences.items()}
    merge_forms = set()
    for model, words in sequences.items():
        for left, right in zip(words, words[1:]):
            joined = left + right
            if any(
                other != model and joined in other_tokens
                for other, other_tokens in token_sets.items()
            ):
                merge_forms.add(joined)

    aligned: Dict[str, List[str]] = {}
    for model, words in sequences.items():
        merged: List[str] = []
        index = 0
        while index < len(words):
            if index + 1 < len(words) and words[index] + words[index + 1] in merge_forms:
                merged.append(words[index] + words[index + 1])
                index += 2
            else:
                merged.append(words[index])
                index += 1
        aligned[model] = merged
    return aligned


def _profile_columns(
    sequences: Dict[str, List[str]], model_order: Sequence[str]
) -> List[Dict[str, Optional[str]]]:
    """Progressively align short insertion sequences into shared word columns."""
    profile: List[Dict[str, Optional[str]]] = []
    processed: List[str] = []
    for model in model_order:
        words = sequences.get(model, [])
        if not words:
            continue
        if not profile:
            profile = [{model: word} for word in words]
            processed.append(model)
            continue

        profile_tokens = []
        for column in profile:
            counts = Counter(token for token in column.values() if token is not None)
            profile_tokens.append(sorted(counts, key=lambda token: (-counts[token], token))[0])
        aligned = _align_pair(profile_tokens, words)
        merged: List[Dict[str, Optional[str]]] = []
        profile_index = 0
        for profile_word, new_word in aligned:
            if profile_word is None:
                column = {prior: None for prior in processed}
                column[model] = new_word
            else:
                column = dict(profile[profile_index])
                column[model] = new_word
                profile_index += 1
            merged.append(column)
        profile = merged
        processed.append(model)

    for column in profile:
        for model in model_order:
            column.setdefault(model, None)
    return profile


def _vote_columns(
    outputs: Dict[str, Optional[str]], model_order: Sequence[str], pivot_model: str
) -> List[Dict[str, Any]]:
    eligible = [model for model in model_order if outputs.get(model)]
    if not eligible:
        return []

    pivot_words = outputs[pivot_model].split()
    aligned_by_model: Dict[str, List[Optional[str]]] = {}
    insertions_by_model: Dict[str, Dict[int, List[str]]] = {}
    for model in eligible:
        words = outputs[model].split()
        aligned = [None] * len(pivot_words)
        insertions: Dict[int, List[str]] = defaultdict(list)
        pivot_index = 0
        for pivot_word, model_word in _align_pair(pivot_words, words):
            if pivot_word is None:
                insertions[pivot_index].append(model_word)
            else:
                aligned[pivot_index] = model_word
                pivot_index += 1
        aligned_by_model[model] = aligned
        insertions_by_model[model] = dict(insertions)

    columns: List[Dict[str, Any]] = []
    for anchor in range(len(pivot_words) + 1):
        insertion_sequences = {
            model: insertions_by_model[model].get(anchor, []) for model in eligible
        }
        nonempty = [model for model in eligible if insertion_sequences[model]]
        if nonempty:
            insertion_profile = _profile_columns(insertion_sequences, eligible)
            for profile_column in insertion_profile:
                columns.append(_make_vote_column(profile_column, eligible, pivot_model))

        if anchor < len(pivot_words):
            token_votes = {
                model: aligned_by_model[model][anchor] for model in eligible
            }
            columns.append(_make_vote_column(token_votes, eligible, pivot_model))

    return columns


def _make_vote_column(
    votes: Dict[str, Optional[str]], eligible: Sequence[str], pivot_model: str
) -> Dict[str, Any]:
    counts = Counter(votes.get(model) for model in eligible)
    top_count = max(counts.values())
    top_choices = [choice for choice, count in counts.items() if count == top_count]
    unique_winner = len(top_choices) == 1
    # A strict majority of the successful segment-level model outputs is
    # required. Failed/skipped models are absent from ``eligible``; a model
    # that ran but omitted this aligned word casts a None vote.
    majority_threshold = len(eligible) // 2 + 1
    resolved = unique_winner and top_count >= majority_threshold
    if unique_winner:
        selected = top_choices[0]
    else:
        pivot_choice = votes.get(pivot_model)
        if pivot_choice in top_choices:
            selected = pivot_choice
        else:
            selected = next((votes.get(model) for model in eligible if votes.get(model) in top_choices), None)

    alternatives = [
        {"token": token, "votes": count}
        for token, count in sorted(
            counts.items(),
            key=lambda item: (-item[1], item[0] is None, item[0] or ""),
        )
    ]
    return {
        "consensus_token": selected if resolved and selected is not None else None,
        "leading_token": selected,
        "resolved": resolved,
        "support": top_count,
        "eligible": len(eligible),
        "alternatives": alternatives,
        "model_tokens": {model: votes.get(model) for model in eligible},
    }


def vote_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Return the equal-weight vote and aligned word-level evidence for one segment."""
    outputs: Dict[str, Optional[str]] = {}
    model_names: Dict[str, str] = {}
    for model, text_field, language_field, engine_field in MODEL_FIELDS:
        raw = record.get(text_field)
        if not isinstance(raw, str) or not raw.strip():
            continue
        normalized, _flags = normalize_with_flags(raw, language=record.get(language_field))
        if not normalized:
            continue
        outputs[model] = normalized
        model_names[model] = str(record.get(engine_field) or model)

    model_order = [model for model, *_ in MODEL_FIELDS if model in outputs]
    if not model_order:
        return {
            "vote_text": "",
            "vote_status": "insufficient_models",
            "vote_model_count": 0,
            "vote_models": [],
            "vote_model_names": {},
            "vote_word_slots": [],
            "vote_reasons": ["no_model_outputs"],
        }

    comparison_sequences = _spacing_aligned_sequences(outputs)
    comparison_outputs = {
        model: " ".join(words) for model, words in comparison_sequences.items()
    }
    pivot_model = min(
        model_order,
        key=lambda model: (
            sum(_distance_ratio(comparison_sequences[model], comparison_sequences[other])
                for other in model_order),
            model_order.index(model),
        ),
    )
    slots = _vote_columns(comparison_outputs, model_order, pivot_model)
    raw_spelling_votes = _raw_spelling_votes(record, model_order)
    for slot in slots:
        slot["consensus_raw_token"] = (
            _preferred_raw_spelling(slot["consensus_token"], raw_spelling_votes)
            if slot.get("consensus_token") is not None else None
        )
        slot["leading_raw_token"] = (
            _preferred_raw_spelling(slot["leading_token"], raw_spelling_votes)
            if slot.get("leading_token") is not None else None
        )
        slot["alternative_raw_tokens"] = {
            alternative["token"]: _preferred_raw_spelling(
                alternative["token"], raw_spelling_votes
            )
            for alternative in slot.get("alternatives", [])
            if alternative.get("token") is not None
        }
    # Vote on normalized words, but retain the most common raw model spelling
    # in the proposed transcript. Normalized comparison text should not rewrite
    # valid orthography such as فضائي into its hamza-folded form فضايي.
    vote_text = " ".join(
        _preferred_raw_spelling(str(slot["consensus_token"]), raw_spelling_votes)
        for slot in slots
        if slot["consensus_token"] is not None
    )
    unresolved = sum(not slot["resolved"] for slot in slots)
    reasons = []
    if len(model_order) < MIN_MODELS_FOR_ACCEPTANCE:
        status = "insufficient_models"
        reasons.append("too_few_model_outputs")
    elif unresolved:
        status = "needs_review"
        reasons.append("word_disagreement")
    else:
        status = "accepted"

    return {
        "vote_text": vote_text,
        "vote_status": status,
        "vote_model_count": len(model_order),
        "vote_models": model_order,
        "vote_model_names": model_names,
        "vote_pivot_model": pivot_model,
        "vote_word_slots": slots,
        "vote_unresolved_words": unresolved,
        "vote_reasons": reasons,
        "vote_version": VOTE_VERSION,
    }


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _save_json(path: Path, data: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def evaluate_video(video_id: str, metadata_dir: Path = METADATA_DIR) -> Dict[str, Any]:
    """Vote every segment, remove the retired A/B triage labels, and save summary."""
    metadata_dir = Path(metadata_dir)
    transcripts_path = metadata_dir / f"{video_id}_transcripts.json"
    if not transcripts_path.exists():
        raise FileNotFoundError(f"{transcripts_path} not found; transcribe segments first.")
    records = _load_json(transcripts_path)
    counts = Counter()
    model_coverage = Counter()
    total_unresolved = 0

    for record in records:
        vote = vote_record(record)
        record.update(vote)
        for model in vote["vote_models"]:
            model_coverage[model] += 1
        counts[vote["vote_status"]] += 1
        total_unresolved += vote.get("vote_unresolved_words", 0)
        for obsolete in ("triage_label", "triage_reasons", "triage_version"):
            record.pop(obsolete, None)

    summary = {
        "vote_version": VOTE_VERSION,
        "video_id": video_id,
        "segments": len(records),
        "counts": {
            status: counts.get(status, 0)
            for status in ("accepted", "needs_review", "insufficient_models")
        },
        "model_coverage": dict(sorted(model_coverage.items())),
        "unresolved_word_slots": total_unresolved,
        "word_vote_rule": "strict_majority_of_successful_model_outputs",
        "minimum_model_outputs_for_automatic_acceptance": MIN_MODELS_FOR_ACCEPTANCE,
    }
    _save_json(transcripts_path, records)
    _save_json(metadata_dir / f"{video_id}_voting_summary.json", summary)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Equal-weight ASR voting and review routing.")
    parser.add_argument("--video-id", action="append", required=True, help="Video ID to vote; repeatable.")
    args = parser.parse_args(argv)
    for video_id in args.video_id:
        summary = evaluate_video(video_id)
        print(
            f"[voter] {video_id}: {summary['counts']} · "
            f"model coverage {summary['model_coverage']} · "
            f"unresolved word slots {summary['unresolved_word_slots']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
