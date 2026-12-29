"""
src/Repetitions.py
==================
Streamlit page: repeated words, hesitation sounds, elongations and stutters found
in the per-engine transcripts, listed against the segments they occur in, with a
count per segment and a total across everything loaded.

All detection lives in src/repetition_finder.py (no Streamlit there).
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]      # project root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import repetition_finder as rf  # noqa: E402
from src import review_store as rs       # noqa: E402


@st.cache_data(show_spinner=False)
def _parse(name: str, data: bytes):
    return rf.parse_upload(name, data)


@st.cache_data(show_spinner="Analysing transcripts...")
def _analyse(segments, text_fields, id_field, start_field, end_field, audio_field, cfg,
             detector_version: str = rf.DETECTOR_VERSION):
    return rf.analyse_all(segments, text_fields, id_field, start_field, end_field,
                          audio_field, cfg)


def _fmt_time(v):
    return "" if v is None else f"{v:.2f}"


def _resolve_audio_path(raw_path: Optional[str]) -> Optional[Path]:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.is_file():
        return p
    rel = ROOT / p
    if rel.is_file():
        return rel
    return None


def _corpus_sources(metadata_dir: Path) -> Dict[str, Path]:
    """Map display label -> transcript/review file path for corpus recordings."""
    sources: Dict[str, Path] = {}
    if not metadata_dir.exists():
        return sources
    for vid in rs.list_videos(metadata_dir):
        tx_path = metadata_dir / f"{vid}_transcripts.json"
        csv_p = metadata_dir / f"{vid}_review.csv"
        if tx_path.is_file():
            sources[f"{vid} (transcripts.json)"] = tx_path
        elif csv_p.is_file():
            sources[f"{vid} (review.csv)"] = csv_p
    for tx_path in sorted(metadata_dir.glob("*_transcripts.json")):
        vid = tx_path.name[:-len("_transcripts.json")]
        label = f"{vid} (transcripts.json)"
        if label not in sources:
            sources[label] = tx_path
    return sources


def _load_segments(metadata_dir: Path) -> Optional[List[Dict[str, Any]]]:
    corpus_map = _corpus_sources(metadata_dir)
    mode_options = ["Corpus recordings", "Upload files"] if corpus_map else ["Upload files"]
    source_mode = st.radio(
        "Transcript source",
        mode_options,
        horizontal=True,
        key="rep_source_mode",
    )

    segments: List[Dict[str, Any]] = []
    if source_mode == "Corpus recordings":
        labels = list(corpus_map.keys())
        selected = st.multiselect(
            "Select corpus recording(s)",
            labels,
            default=labels[:1],
            key="rep_corpus_select",
        )
        if not selected:
            st.info("Select one or more corpus recordings to analyse.")
            return None
        for label in selected:
            path = corpus_map[label]
            try:
                segments.extend(_parse(path.name, path.read_bytes()))
            except Exception as exc:  # noqa: BLE001
                st.error(f"{path.name}: {exc}")
        return segments or None

    files = st.file_uploader(
        "Transcript files: JSON, JSONL, CSV or TXT (one segment per .txt file)",
        type=["json", "jsonl", "csv", "txt"],
        accept_multiple_files=True,
        key="rep_file_uploader",
    )
    if not files:
        st.info(
            "Upload one or more files to begin. JSON/JSONL/CSV segments can carry one text "
            "field per engine (e.g. asr_a_text, asr_b_text, ...), or upload plain .txt files "
            "(one segment transcript per file)."
        )
        return None
    for f in files:
        try:
            segments.extend(_parse(f.name, f.getvalue()))
        except Exception as exc:  # noqa: BLE001
            st.error(f"{f.name}: {exc}")
    return segments or None


def render_repetitions(metadata_dir: Optional[Path] = None) -> None:
    """Render the Repetitions, hesitations & elongations page."""
    meta_dir = Path(metadata_dir) if metadata_dir is not None else (ROOT / "metadata")

    st.markdown(
        """<section class="cs-hero">
          <div class="cs-eyebrow">CORPUS STUDIO  /  TRANSCRIPT ANALYSIS</div>
          <h1>🔁 Repetitions, hesitations &amp; elongations</h1>
          <p>Finds thinking sounds (ممم، اااه), stretched words (بفكررر), repeated words
          (بفكر بفكر), repeated phrases and stutters in each engine's transcript. A finding
          counts if <b>any</b> engine produced it. Use the <b>raw</b> engine transcripts:
          normalisation (and Whisper itself) often removes exactly these things.</p>
          <div class="cs-hero-meta">
            <span class="cs-chip">◎ Hesitations &amp; laughter</span>
            <span class="cs-chip">⌁ Elongations &amp; stutters</span>
            <span class="cs-chip">✦ Cross-engine max counts</span>
          </div>
        </section>""",
        unsafe_allow_html=True,
    )

    segments = _load_segments(meta_dir)
    if not segments:
        return

    paths = rf.string_fields(segments)
    guessed = rf.guess_text_fields(segments)
    none_opt = "(none)"

    with st.sidebar:
        st.header("Repetitions: Fields")
        text_fields = st.multiselect(
            "Transcript fields (one per engine)", paths, default=guessed,
            key="rep_text_fields",
            help="Pick every field that holds an engine's raw transcript. "
                 "Don't include normalised or already-cleaned text.",
        )
        id_guess = rf.pick_field(paths, rf.ID_CANDIDATES)
        id_opts = [none_opt] + paths
        id_field = st.selectbox(
            "Segment id", id_opts,
            index=id_opts.index(id_guess) if id_guess in id_opts else 0,
            key="rep_id_field",
        )
        all_paths = sorted({p for s in segments[:300] for p in rf.flatten(s)})
        s_guess = rf.pick_field(all_paths, rf.START_CANDIDATES)
        e_guess = rf.pick_field(all_paths, rf.END_CANDIDATES)
        a_guess = rf.pick_field(all_paths, rf.AUDIO_CANDIDATES)
        opts = [none_opt] + all_paths
        start_field = st.selectbox(
            "Start time (s)", opts,
            index=opts.index(s_guess) if s_guess in opts else 0,
            key="rep_start_field",
        )
        end_field = st.selectbox(
            "End time (s)", opts,
            index=opts.index(e_guess) if e_guess in opts else 0,
            key="rep_end_field",
        )
        audio_field = st.selectbox(
            "Audio path (optional)", opts,
            index=opts.index(a_guess) if a_guess in opts else 0,
            key="rep_audio_field",
        )

        st.header("Repetitions: Detection")
        elong_min = st.slider("Stretched letter = same letter at least N times", 2, 6, 3, key="rep_elong_min")
        max_gap = st.slider("Words allowed between repeats", 0, 2, 0, key="rep_max_gap")
        max_phrase = st.slider("Longest repeated phrase (words)", 2, 4, 3, key="rep_max_phrase")
        detect_laugh = st.checkbox("Detect laughter (ههههه)", True, key="rep_detect_laugh")
        detect_partial = st.checkbox("Detect stutters (بف بفكر)", True, key="rep_detect_partial")
        frag_min = st.slider(
            "Shortest stutter fragment (letters)", 1, 4, 2,
            disabled=not detect_partial, key="rep_frag_min",
        )
        extra = st.text_area(
            "Extra filler words (one per line)", "",
            help="Exact words to treat as hesitations, e.g. يعني",
            key="rep_extra_fillers",
        )

    if not text_fields:
        st.warning("Pick at least one transcript field in the sidebar.")
        return

    cfg = rf.DetectorSettings(
        elongation_min=elong_min, max_gap=max_gap, max_phrase_len=max_phrase,
        detect_laughter=detect_laugh, detect_partial=detect_partial, fragment_min_len=frag_min,
        extra_fillers=tuple(w.strip() for w in extra.splitlines() if w.strip()),
    )

    reports = _analyse(
        segments, tuple(text_fields),
        None if id_field == none_opt else id_field,
        None if start_field == none_opt else start_field,
        None if end_field == none_opt else end_field,
        None if audio_field == none_opt else audio_field,
        cfg,
        rf.DETECTOR_VERSION,
    )

    n_engines = len(text_fields)
    with st.sidebar:
        st.header("Repetitions: Filters")
        cats = st.multiselect(
            "Categories", list(rf.CATEGORIES), default=list(rf.CATEGORIES),
            format_func=lambda c: rf.CATEGORY_LABELS[c], key="rep_cats",
        )
        min_eng = st.number_input(
            "Found by at least N engines", 1, max(n_engines, 1), 1,
            disabled=n_engines < 2, key="rep_min_eng",
            help="1 = show everything, even if only one model produced it.",
        )
        only_with = st.checkbox("Only segments with findings", True, key="rep_only_with")
        query = st.text_input("Search segment id or text", key="rep_query")
        sort = st.selectbox("Sort", ["Segment order", "Most findings first"], key="rep_sort")

    if not cats:
        st.warning("Select at least one category.")
        return

    # ----------------------------------------------------------------------- #
    # Per-file category drops (reflected in UI tables and CSV/JSON exports)
    # ----------------------------------------------------------------------- #
    sources = list(dict.fromkeys(r.source for r in reports))
    drop_by_source: Dict[str, List[str]] = {}
    if sources:
        with st.expander("Drop categories for current file(s)", expanded=True):
            st.caption(
                "Exclude specific repetition categories for a file (for example, drop "
                "Repeated phrase for one recording). Excluded categories are omitted "
                "from the counts, segment details, and downloaded CSV/JSON files."
            )
            cols = st.columns(min(len(sources), 2))
            for idx, src_name in enumerate(sources):
                label = src_name or "(unnamed file)"
                with cols[idx % len(cols)]:
                    dropped = st.multiselect(
                        f"Drop for {label}",
                        cats,
                        default=[],
                        format_func=lambda c: rf.CATEGORY_LABELS[c],
                        key=f"rep_drop_{idx}_{src_name}",
                    )
                    if dropped:
                        drop_by_source[src_name] = dropped

    shown_cats = rf.active_categories(reports, cats, drop_by_source)
    if not shown_cats:
        st.warning("All categories are dropped for the loaded file(s).")
        return

    # ----------------------------------------------------------------------- #
    # Totals
    # ----------------------------------------------------------------------- #
    summ = rf.summarise(reports, cats, int(min_eng), drop_by_source=drop_by_source)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Segments analysed", summ["n_segments"])
    c2.metric("Segments with findings", summ["segments_with_findings"])
    c3.metric("Total findings", summ["instances"])
    c4.metric("Engines compared", n_engines)

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Totals by category")
        st.dataframe(pd.DataFrame([{
            "Category": rf.CATEGORY_LABELS[c], "Findings": d["instances"],
            "Segments": d["segments"], "Found by one engine only": d["single_engine"],
        } for c, d in summ["by_category"].items()]), hide_index=True, use_container_width=True)
    with right:
        st.subheader("Findings seen by each engine")
        st.dataframe(pd.DataFrame([
            {"Engine": e, "Findings": n} for e, n in summ["by_engine"].items()
        ]), hide_index=True, use_container_width=True)
        st.caption(
            "A finding seen by several engines is counted once in the totals "
            "(the highest count among engines) but once for each engine here."
        )

    # ----------------------------------------------------------------------- #
    # Per-segment counts
    # ----------------------------------------------------------------------- #
    view = []
    q = query.strip().lower()
    for r in reports:
        eff_cats = rf.effective_categories(r.source, cats, drop_by_source)
        merged = r.filtered(eff_cats, int(min_eng))
        if only_with and not merged:
            continue
        if q and q not in (r.seg_id + " " + " ".join(r.texts.values())).lower():
            continue
        view.append((r, merged, eff_cats))
    if sort == "Most findings first":
        view.sort(key=lambda rm: -sum(m.count for m in rm[1]))

    st.subheader(f"Counts per segment ({len(view)} shown)")
    rows = []
    for r, merged, _ in view:
        c = Counter()
        for m in merged:
            c[m.category] += m.count
        rows.append({
            "Segment": r.seg_id, "Source": r.source,
            "Start": r.start, "End": r.end,
            **{rf.CATEGORY_SHORT[k]: c[k] for k in shown_cats}, "Total": sum(c.values()),
        })
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.info("Nothing matches the current filters.")

    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Download findings (CSV)",
        rf.findings_csv_bytes(reports, cats, int(min_eng), drop_by_source=drop_by_source),
        "repetition_findings.csv", "text/csv", key="rep_dl_findings",
    )
    d2.download_button(
        "Download per-segment counts (CSV)",
        rf.segments_csv_bytes(reports, cats, int(min_eng), drop_by_source=drop_by_source),
        "repetition_segment_counts.csv", "text/csv", key="rep_dl_segments",
    )
    d3.download_button(
        "Download full report (JSON)",
        rf.report_json_bytes(reports, cats, int(min_eng), drop_by_source=drop_by_source),
        "repetition_report.json", "application/json", key="rep_dl_json",
    )

    # ----------------------------------------------------------------------- #
    # Segment details (paginated)
    # ----------------------------------------------------------------------- #
    if view:
        st.subheader("Segment details")
        pc1, pc2 = st.columns([1, 1])
        page_size = pc1.selectbox("Segments per page", [10, 25, 50, 100], index=1, key="rep_page_size")
        n_pages = max(1, -(-len(view) // page_size))
        page = pc2.number_input("Page", 1, n_pages, 1, key="rep_page")
        chunk = view[(page - 1) * page_size: page * page_size]

        legend = " ".join(
            f'<span style="background:{rf.CATEGORY_COLOURS[c]};padding:1px 6px;'
            f'border-radius:4px">{rf.CATEGORY_SHORT[c]}</span>' for c in shown_cats
        )
        st.markdown(legend, unsafe_allow_html=True)

        for r, merged, eff_cats in chunk:
            c = Counter()
            for m in merged:
                c[m.category] += m.count
            total = sum(c.values())
            when = f" · {_fmt_time(r.start)}–{_fmt_time(r.end)} s" if r.start is not None else ""
            parts = ", ".join(f"{rf.CATEGORY_SHORT[k]} {c[k]}" for k in eff_cats if c[k])
            title = f"Segment {r.seg_id}{when} · {total} finding(s)" + (f": {parts}" if parts else "")
            with st.expander(title, expanded=len(chunk) <= 5 and total > 0):
                audio_file = _resolve_audio_path(r.audio_path)
                if audio_file is not None:
                    st.audio(str(audio_file))
                if merged:
                    st.dataframe(pd.DataFrame([{
                        "Type": rf.CATEGORY_SHORT[m.category], "Pattern": m.key, "Count": m.count,
                        "Engines": f"{len(m.engines)}/{len(r.texts)}",
                        "Found by": rf.found_by(m), "Written as": rf.written_as(m),
                    } for m in merged]), hide_index=True, use_container_width=True)
                for eng, text in r.texts.items():
                    fs = [f for f in r.findings_by_engine.get(eng, []) if f.category in eff_cats]
                    st.markdown(f"**{eng}**")
                    st.markdown(rf.highlight_html(text, fs), unsafe_allow_html=True)


if __name__ == "__main__":
    st.set_page_config(page_title="Repetitions & fillers", page_icon="🔁", layout="wide")
    render_repetitions()
