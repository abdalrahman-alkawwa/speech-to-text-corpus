"""Apply segmentation accuracy fixes. Run from the project root: python apply_fixes.py
Nothing is written unless every edit matches exactly once and both files compile.
Originals are saved as *.py.bak."""
import re
import shutil
import textwrap
from pathlib import Path


def edit(text, pattern, block, mode):
    """Insert/replace a block at the single line matching pattern, keeping its indent."""
    matches = list(re.finditer(rf"^([ \t]*){pattern}[ \t]*$", text, re.M))
    if len(matches) != 1:
        raise SystemExit(f"Expected 1 match for {pattern!r}, found {len(matches)}. Nothing changed.")
    m = matches[0]
    indent = m.group(1) + ("    " if mode == "inside" else "")
    new = textwrap.indent(textwrap.dedent(block).strip("\n"), indent)
    if mode == "before":
        return text[:m.start()] + new + "\n\n" + text[m.start():]
    if mode in ("after", "inside"):
        return text[:m.end()] + "\n" + new + text[m.end():]
    return text[:m.start()] + new + text[m.end():]  # replace


classifier = Path("src/classifier.py")
segmenter = Path("src/segmenter.py")
c = classifier.read_text(encoding="utf-8")
s = segmenter.read_text(encoding="utf-8")

# 1. No unchecked boundary between "speech" and "mixed"
c = edit(c, r"frame_duration = frame_size / sr", '''
# Treat uncertain frames as speech so no unchecked boundary separates them.
frame_labels = [
    {**f, "label": "speech"} if f["label"] == "mixed" else f
    for f in frame_labels
]
''', "after")

# 1b. Never absorb short speech into silence or music
c = edit(c, r"if duration >= min_duration:",
         'if duration >= min_duration or regions[index]["label"] == "speech":', "replace")

# 2. Longer minimum pause, and a minimum quietness for every cut
s = edit(s, r"MIN_PAUSE_SEC = 0\.15\b.*", '''
MIN_PAUSE_SEC = 0.25               # long stop closures can reach ~0.15 s
MIN_CUT_DEPTH_DB = 10.0            # any cut must be this far below speech level
''', "replace")

s = edit(s, r"if candidates:", '''
# Reject word gaps that are not actually quiet in the waveform.
candidates = [
    item for item in candidates
    if (item.get("acoustic_depth_db") or 0.0) >= MIN_CUT_DEPTH_DB
]
''', "before")

# 3. Skip word-splitting pauses BEFORE picking the longest one
s = edit(s, r"lo, hi = max\(runs, key=score\)", '''
runs = [
    r for r in runs
    if not _cut_splits_word(
        win_start + 0.5 * (r[0] + r[1]) * frame_sec, word_timestamps or []
    )
]
if not runs:
    return None
lo, hi = max(runs, key=score)
''', "replace")

s, n = re.subn(
    r"(min_segment_duration_sec: float = MIN_SEGMENT_DURATION_SEC,)(\s*\) -> Optional\[Dict\[str, Any\]\]:)",
    r"\1\n    word_timestamps: Optional[List[Dict[str, Any]]] = None,\2", s)
if n != 1:
    raise SystemExit("Could not update _find_pause_cut_in_window. Nothing changed.")

s = edit(s, r"pause_details = _find_pause_cut_in_window\(",
         "word_timestamps=word_timestamps,", "inside")

# 4. No safe cut in range: take the next safe pause instead of the whole region
s = edit(s, r"if strict_word_boundaries:", '''
if strict_word_boundaries and speech_db is not None:
    offset = max_segment_duration_sec
    while offset < remaining_sec:
        later = _find_pause_cut_in_window(
            audio=audio, sr=sr, current_cut_sec=current_cut_sec,
            region_end_sec=region_end_sec,
            window_sec=(offset, offset + 5.0),
            frame_sec=frame_sec, min_frames=min_frames,
            threshold=speech_db - PAUSE_DEPTH_DB,
            target_time=current_cut_sec + offset,
            min_segment_duration_sec=min_segment_duration_sec,
            word_timestamps=word_timestamps,
        )
        if later is not None:
            later["status"] = "flagged_manual_review"  # over-length clip
            later["pause_depth_db"] = speech_db - later["cut_energy_db"]
            return later
        offset += 4.5  # overlap so a pause on a window edge is not missed
''', "before")

compile(c, str(classifier), "exec")
compile(s, str(segmenter), "exec")
for path, text in ((classifier, c), (segmenter, s)):
    shutil.copy(path, f"{path}.bak")
    path.write_text(text, encoding="utf-8")
print("Fixes applied. Originals saved as .bak files.")
