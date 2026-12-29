"""Tests for src/repetition_finder.py and src/Repetitions.py wiring."""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import repetition_finder as rf  # noqa: E402


class TestRepetitionFinder(unittest.TestCase):
    def test_detect_all_categories(self):
        text = "اممم ههههه بفكررر الكورة الكورة انا رايح انا رايح بف بفكر"
        findings = rf.detect(text)
        cats = {f.category for f in findings}
        self.assertEqual(
            cats,
            {"hesitation", "laughter", "elongation", "word_repeat", "phrase_repeat", "partial_repeat"},
        )

    def test_merge_takes_max_over_engines(self):
        texts = {
            "asr_a": "اممم الكورة الكورة",
            "asr_b": "الكورة الكورة",
        }
        _, merged = rf.analyse_texts(texts)
        by_key = {(m.category, m.key): m for m in merged}
        self.assertEqual(by_key[("hesitation", rf.HES_KEY_HUM)].count, 1)
        self.assertEqual(by_key[("hesitation", rf.HES_KEY_HUM)].engines, {"asr_a": 1})
        self.assertEqual(by_key[("word_repeat", "الكوره")].count, 1)
        self.assertEqual(by_key[("word_repeat", "الكوره")].engines, {"asr_a": 1, "asr_b": 1})

    def test_guess_text_fields_excludes_normalized_and_voted(self):
        segments = [
            {
                "segment_id": "seg_1",
                "audio_path": "data/segments/seg_1.wav",
                "asr_a_text": "أهلاً بك",
                "asr_b_text": "اهلا بك",
                "asr_a_text_norm": "اهلا بك",
                "asr_b_eval_text": "اهلا بك",
                "vote_text": "اهلا بك",
                "final_transcript": "اهلا بك",
            }
        ]
        guessed = rf.guess_text_fields(segments)
        self.assertEqual(set(guessed), {"asr_a_text", "asr_b_text"})

    def test_exports_non_empty(self):
        segments = [
            {
                "segment_id": "s1",
                "start_sec": 0.0,
                "end_sec": 2.5,
                "asr_a_text": "اممم الكورة الكورة",
            }
        ]
        reports = rf.analyse_all(
            segments,
            text_fields=["asr_a_text"],
            id_field="segment_id",
            start_field="start_sec",
            end_field="end_sec",
        )
        self.assertIn("hesitation", rf.findings_csv_bytes(reports).decode("utf-8-sig"))
        self.assertIn("s1", rf.segments_csv_bytes(reports).decode("utf-8-sig"))
        self.assertIn("summary", rf.report_json_bytes(reports).decode("utf-8"))

    def test_dialect_yes_what_not_flagged_as_hesitation(self):
        for text in ("اه", "آه", "أه", "اها", "ايه", "إيه", "اه اهلا"):
            self.assertEqual(rf.detect(text), [], msg=f"Unexpected finding for {text!r}")

        # Stretched forms still count as hesitations
        for text in ("ااه", "ااااه", "اههه", "ايييي"):
            cats = [f.category for f in rf.detect(text)]
            self.assertEqual(cats, ["hesitation"], msg=f"Expected hesitation for {text!r}")

    def test_drop_by_source_updates_summary_and_exports(self):
        segs_a = [
            {
                "segment_id": "a1",
                "__source__": "file_a.json",
                "asr_a_text": "اممم انا رايح انا رايح",
            }
        ]
        segs_b = [
            {
                "segment_id": "b1",
                "__source__": "file_b.json",
                "asr_a_text": "انا رايح انا رايح",
            }
        ]
        reports = rf.analyse_all(segs_a + segs_b, text_fields=["asr_a_text"], id_field="segment_id")
        # Single-file drop: column itself is omitted from segments CSV
        single_drop = {"file_a.json": ["phrase_repeat"]}
        reports_a = [reports[0]]
        seg_csv = rf.segments_csv_bytes(reports_a, drop_by_source=single_drop).decode("utf-8-sig")
        header = seg_csv.splitlines()[0].split(",")
        self.assertNotIn("phrase_repeat", header)
        self.assertIn("hesitation", header)
        find_csv = rf.findings_csv_bytes(reports_a, drop_by_source=single_drop).decode("utf-8-sig")
        self.assertNotIn("phrase_repeat", find_csv)
        self.assertIn("hesitation", find_csv)

        # Multi-file drop: only file_a drops phrase_repeat; file_b keeps it
        summ = rf.summarise(reports, drop_by_source=single_drop)
        self.assertEqual(summ["by_category"]["phrase_repeat"]["instances"], 1)
        self.assertEqual(summ["by_category"]["hesitation"]["instances"], 1)

    def test_prefers_original_source_file_over_assigned_segment_id(self):
        segments = [
            {
                "segment_id": "seg_abc_000001",
                "source_file": "orig_clip_017.wav",
                "asr_a_text": "اممم الكورة الكورة",
            },
            {
                "segment_id": "seg_abc_000002",
                "source_file": None,
                "asr_a_text": "بفكررر",
            },
        ]
        paths = rf.string_fields(segments)
        id_field = rf.pick_field(paths, rf.ID_CANDIDATES)
        self.assertEqual(id_field, "source_file")

        reports = rf.analyse_all(segments, text_fields=["asr_a_text"], id_field=id_field)
        self.assertEqual([r.seg_id for r in reports], ["orig_clip_017.wav", "seg_abc_000002"])

        find_csv = rf.findings_csv_bytes(reports).decode("utf-8-sig")
        seg_csv = rf.segments_csv_bytes(reports).decode("utf-8-sig")
        self.assertIn("orig_clip_017.wav", find_csv)
        self.assertNotIn("seg_abc_000001", find_csv)
        self.assertIn("orig_clip_017.wav", seg_csv)
        self.assertNotIn("seg_abc_000001", seg_csv)
        self.assertIn("seg_abc_000002", seg_csv)

    def test_parse_txt_segment_file(self):
        sample = (
            "\ufeffلان هو دلوقتي العقل المدبر، اللي فريق نادي الزمالك كله هنا بيستلم، "
            "وهنا هو اللي بيبني اللعبه برضه. بص هنا، فتوح بيعمل ادوار دفاعيه، هو برضه "
            "مش زايد بس بيعمل ادوار دفاعيه في حالة زيادة شيكوبانزا قدام، عشان الكورة، "
            "الكورة دي كانت مرتده، هو اللي قافل."
        )
        segs = rf.parse_upload("seg_001.txt", sample.encode("utf-8"))
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0]["segment_id"], "seg_001")
        self.assertEqual(segs[0]["__source__"], "seg_001.txt")
        self.assertFalse(segs[0]["transcript"].startswith("\ufeff"))

        text_fields = rf.guess_text_fields(segs)
        self.assertEqual(text_fields, ["transcript"])
        id_field = rf.pick_field(rf.string_fields(segs), rf.ID_CANDIDATES)
        self.assertEqual(id_field, "segment_id")

        reports = rf.analyse_all(segs, text_fields=text_fields, id_field=id_field)
        summ = rf.summarise(reports)
        self.assertEqual(summ["n_segments"], 1)
        self.assertEqual(summ["by_category"]["word_repeat"]["instances"], 1)
        self.assertEqual(reports[0].merged[0].key, "الكوره")

    def test_repetitions_page_imports_cleanly(self):
        from src import Repetitions  # noqa: F401

        self.assertTrue(callable(Repetitions.render_repetitions))


if __name__ == "__main__":
    unittest.main()
