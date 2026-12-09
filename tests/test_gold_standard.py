import csv
import json

import pytest

from scripts import evaluate_gold_standard as gold


def _write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_edit_counts_and_empty_hypothesis_metrics():
    assert gold.edit_counts(["a", "b", "c"], ["a", "x"]) == (2, 1, 1, 0)
    metrics = gold.text_metrics("كلمة أخرى", "")
    assert metrics["wer"] == 1.0
    assert metrics["deletions"] == 2
    assert metrics["exact_match"] is False


def test_evaluation_uses_automatic_status_and_excludes_missing_model_from_rate(tmp_path):
    review = tmp_path / "clip_review.csv"
    reviewed = tmp_path / "clip_review_gold.csv"
    output = tmp_path / "out"
    _write_csv(review, [{
        "segment_id": "s1", "status": "accepted", "review_status": "corrected",
        "automatic_status": "human_choice", "model_B_transcript": "كلمة صحيحة",
        "model_A_transcript": "كلمة صحيحة",
    }, {
        "segment_id": "s2", "status": "accepted", "review_status": "corrected",
        "automatic_status": "accepted", "model_B_transcript": "",
    }], ["segment_id", "status", "review_status", "automatic_status",
         "model_A_transcript", "model_B_transcript"])
    _write_csv(reviewed, [{"segment_id": "s1", "gold_transcript": "كلمة صحيحة"},
                          {"segment_id": "s2", "gold_transcript": "كلمة صحيحة"}],
               ["segment_id", "gold_transcript"])

    assert gold.main(["--review-csv", str(review), "--gold-csv", str(reviewed),
                      "--gold-column", "gold_transcript", "--output-dir", str(output)]) == 0
    rows = gold.read_csv(output / "clip_gold_segment_results.csv")
    assert rows[0]["automatic_status"] == "human_choice"
    summary = json.loads((output / "clip_gold_triage_summary.json").read_text(encoding="utf-8"))
    assert summary["automatic_status_counts"]["human_choice"]["model_B_exact_rate"] == 1.0
    assert summary["automatic_status_counts"]["accepted"]["model_B_exact_rate"] is None
    assert summary["automatic_status_counts"]["accepted"]["model_B_missing"] == 1


def test_review_csv_final_transcript_is_default_reference(tmp_path):
    review = tmp_path / "clip_review.csv"
    output = tmp_path / "out"
    _write_csv(review, [{"segment_id": "s1", "final_transcript": "النص النهائي",
                         "model_B_transcript": "النص النهائي", "automatic_status": "accepted"}],
               ["segment_id", "final_transcript", "model_B_transcript", "automatic_status"])
    assert gold.main(["--review-csv", str(review), "--output-dir", str(output)]) == 0
    rows = gold.read_csv(output / "clip_gold_segment_results.csv")
    assert rows[0]["gold_transcript"] == "النص النهائي"
    assert rows[0]["model_B_exact_for_triage"] == "True"


def test_template_refuses_to_overwrite_existing_gold(tmp_path):
    review = tmp_path / "clip_review.csv"
    output = tmp_path / "gold.csv"
    _write_csv(review, [{"segment_id": "s1"}], ["segment_id"])
    output.write_text("human gold", encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        gold.make_template(review, output)
    assert output.read_text(encoding="utf-8") == "human gold"
