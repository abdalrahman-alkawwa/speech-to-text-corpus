"""Streamlit page: upload audio clips and check whether they were cut mid-word."""

import gc
import html
import io
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

from src import cut_checker as cc

STATE_KEY = "cut_checker_raw"          # decoded audio + Whisper words (survives reruns)
UPLOAD_TYPES = [ext.lstrip(".") for ext in cc.AUDIO_EXTS]

VERDICT_STYLE = {
    "FLAG": ("#ff9aaa", "rgba(225,91,112,.16)", "rgba(225,91,112,.4)"),
    "REVIEW": ("#ffd27a", "rgba(240,180,75,.18)", "rgba(240,180,75,.4)"),
    "OK": ("#8ee0d1", "rgba(86,197,181,.12)", "rgba(86,197,181,.35)"),
    "ERROR": ("#9ba8bb", "rgba(155,168,187,.14)", "rgba(155,168,187,.35)"),
}
RISK_COLORS = {"FLAG": "#e15b70", "REVIEW": "#f0b44b", "OK": "#56c5b5"}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _badge(verdict: str) -> str:
    color, background, border = VERDICT_STYLE.get(verdict, VERDICT_STYLE["ERROR"])
    return (
        f"<span style='display:inline-block;padding:.2rem .65rem;border:1px solid {border};"
        f"border-radius:999px;background:{background};color:{color};font-weight:750;"
        f"font-size:.8rem;letter-spacing:.05em'>{html.escape(verdict)}</span>"
    )


def _reason_chips(reasons: List[str]) -> str:
    if not reasons:
        return "<span style='color:#9ba8bb'>Nothing suspicious at either edge.</span>"
    return "".join(
        "<div style='margin:.25rem 0;padding:.45rem .7rem;border:1px solid rgba(225,91,112,.3);"
        "border-radius:8px;background:rgba(225,91,112,.08);color:#ffc2cc;font-size:.84rem'>"
        f"{html.escape(reason)}</div>"
        for reason in reasons
    )


def _wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, audio, sr, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def _edge_color(risk: Optional[float], cfg: cc.CutSettings) -> str:
    if risk is None:
        return "#9ba8bb"
    return RISK_COLORS[cc.verdict_for(risk, cfg)]


def _release_models(timer: Optional[cc.WordTimer], vad: Optional[cc.EdgeVAD] = None) -> None:
    """Free Whisper and Silero VAD before the other pages load Cohere/Gemma."""
    if timer is not None:
        timer.release()
    if vad is not None:
        vad.release()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - torch is optional here
        pass
    try:
        from src import transcriber

        transcriber.unload_model()
    except Exception:  # noqa: BLE001 - best effort only
        pass


# --------------------------------------------------------------------------- #
# Running the check
# --------------------------------------------------------------------------- #
def _resolve_local_files(local_inputs: List[str]) -> List[Path]:
    """Validate and expand local file/folder paths into an ordered, deduplicated list of audio files."""
    missing = [
        item for item in local_inputs
        if not Path(item).expanduser().exists()
    ]
    if missing:
        raise FileNotFoundError(f"Path not found: {missing[0]}")
    collected = cc.collect_files(local_inputs)
    if not collected:
        raise ValueError("No supported audio files were found in the specified path(s).")
    return collected


def _score_entry(entry: Dict[str, Any], cfg: cc.CutSettings) -> Dict[str, Any]:
    """Score a single decoded clip entry (or return a resumed record as-is)."""
    if entry.get("resumed_record") is not None:
        return entry["resumed_record"]
    if entry.get("error"):
        return {
            "file": entry["name"], "verdict": "ERROR", "risk": None,
            "reasons": [entry["error"]], "_words": [],
        }
    rec = cc.analyse_audio(
        entry["audio"], entry["sr"], entry["name"],
        entry.get("words"), cfg, entry.get("notes"),
        vad_probs=entry.get("vad_probs"),
    )
    rec["_audio"], rec["_sr"] = entry["audio"], entry["sr"]
    return rec


def _run_checks(
    files,
    local_files: Optional[List[Path]],
    use_vad: bool,
    use_whisper: bool,
    model_name: str,
    language: Optional[str],
    cfg: cc.CutSettings,
    progress_csv: Optional[Path] = None,
    resume: bool = True,
):
    """Decode every upload and local clip, run optional VAD/Whisper, and stream progress to CSV."""
    items: List[Dict[str, Any]] = [
        {"name": upload.name, "upload": upload, "local_path": None}
        for upload in (files or [])
    ] + [
        {"name": str(path.resolve()), "upload": None, "local_path": path}
        for path in (local_files or [])
    ]
    raw: List[Dict[str, Any]] = []
    pending_items: List[Dict[str, Any]] = []
    skipped_count = 0

    if progress_csv is not None and resume and progress_csv.is_file():
        existing_records = cc.load_csv_records(progress_csv)
        judged_by_path: Dict[str, Dict[str, Any]] = {}
        for rec in existing_records:
            raw_file = rec.get("file") or ""
            p = Path(raw_file).expanduser()
            key = str(p.resolve() if p.is_absolute() else (progress_csv.parent / p).resolve())
            judged_by_path[key] = rec
        for item in items:
            if item["local_path"] is not None:
                key = str(item["local_path"].resolve())
                if key in judged_by_path:
                    raw.append({"name": item["name"], "resumed_record": judged_by_path[key]})
                    skipped_count += 1
                    continue
            pending_items.append(item)
    else:
        if progress_csv is not None and not resume and progress_csv.exists():
            progress_csv.unlink()
        pending_items = items

    with st.status("Checking audio clips…", expanded=True) as status:
        if progress_csv is not None:
            status.write(f"Progress CSV: {progress_csv}")
        if skipped_count:
            status.write(
                f"Resuming: skipping {skipped_count} already-judged clip(s), "
                f"checking {len(pending_items)} remaining…"
            )

        vad = None
        timer = None
        if pending_items:
            if use_vad:
                status.write("Loading Silero VAD…")
                try:
                    vad = cc.EdgeVAD()
                except Exception as exc:  # noqa: BLE001
                    st.warning(
                        "Silero VAD is unavailable, so VAD edge scoring will be skipped. "
                        f"Details: {exc}"
                    )
            if use_whisper:
                status.write(f"Loading faster-whisper ({model_name})…")
                try:
                    timer = cc.WordTimer("faster-whisper", model_name, language)
                except RuntimeError as exc:
                    st.warning(
                        "Whisper is unavailable, so word-boundary scoring will be skipped. "
                        f"Details: {exc}"
                    )
            progress = st.progress(0.0)
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    for index, item in enumerate(pending_items, start=1):
                        status.write(f"{index}/{len(pending_items)} · {Path(item['name']).name}")
                        if item["upload"] is not None:
                            path = Path(tmp) / f"{index:05d}_{Path(item['name']).name}"
                            path.write_bytes(item["upload"].getvalue())
                        else:
                            path = item["local_path"]
                        entry: Dict[str, Any] = {"name": item["name"], "notes": []}
                        try:
                            entry["audio"], entry["sr"] = cc.load_audio(path)
                            entry["vad_probs"] = None
                            if vad is not None:
                                try:
                                    entry["vad_probs"] = vad.edge_probs(entry["audio"], entry["sr"])
                                    if entry["vad_probs"] is None:
                                        entry["notes"].append("clip too short for VAD edge check")
                                except Exception as exc:  # noqa: BLE001
                                    entry["notes"].append(
                                        f"vad failed: {exc} (continuing without it)"
                                    )
                            entry["words"] = None
                            if timer is not None:
                                try:
                                    entry["words"] = timer.words(path)
                                except Exception as exc:  # noqa: BLE001
                                    entry["notes"].append(
                                        f"whisper failed: {exc} (continuing without it)"
                                    )
                        except Exception as exc:  # noqa: BLE001
                            entry["error"] = str(exc)

                        rec = _score_entry(entry, cfg)
                        if progress_csv is not None:
                            cc.append_csv_record(progress_csv, rec)
                        raw.append(entry)
                        progress.progress(index / len(pending_items))
            finally:
                _release_models(timer, vad)
                del timer, vad
        status.update(
            label=f"Checked {len(pending_items)} clip(s)"
            + (f" (skipped {skipped_count} resumed)" if skipped_count else ""),
            state="complete",
            expanded=False,
        )
    return raw


def _score(raw: List[Dict[str, Any]], cfg: cc.CutSettings) -> List[Dict[str, Any]]:
    """Cheap: re-score stored audio so sliders update instantly without re-running models."""
    return [_score_entry(entry, cfg) for entry in raw]


# --------------------------------------------------------------------------- #
# Results table + detail view
# --------------------------------------------------------------------------- #
def _results_frame(records: List[Dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "File": rec["file"],
            "Verdict": rec["verdict"],
            "Risk": rec.get("risk"),
            "Start risk": rec.get("start_risk"),
            "End risk": rec.get("end_risk"),
            "Duration (s)": rec.get("duration_sec"),
            "Start dB below speech": rec.get("start_depth_db"),
            "End dB below speech": rec.get("end_depth_db"),
            "First word": rec.get("first_word"),
            "Last word": rec.get("last_word"),
        }
        for rec in records
    ])


def _downsample_envelope(audio: np.ndarray, points: int = 1600):
    bin_size = max(1, len(audio) // points)
    usable = (len(audio) // bin_size) * bin_size
    env = np.abs(audio[:usable]).reshape(-1, bin_size).max(axis=1)
    return (np.arange(len(env)) + 0.5) * bin_size, env


def _edge_figure(rec: Dict[str, Any], cfg: cc.CutSettings):
    """Full-clip envelope plus zoomed waveform of the first and last moments."""
    audio, sr = rec.get("_audio"), rec.get("_sr")
    if audio is None or sr is None:
        file_path = Path(rec["file"]) if rec.get("file") else None
        if file_path is not None and file_path.is_file():
            try:
                audio, sr = cc.load_audio(file_path)
            except Exception as exc:  # noqa: BLE001
                st.warning(f"Could not load audio preview: {exc}")
                return
        else:
            st.info("Audio waveform preview is unavailable for this resumed record.")
            return
    duration = len(audio) / sr
    zoom = min(0.8, duration / 2)
    edge_sec = cfg.edge_sec
    words = rec.get("_words") or []
    start_color = _edge_color(rec.get("start_risk"), cfg)
    end_color = _edge_color(rec.get("end_risk"), cfg)

    figure = plt.figure(figsize=(12, 5.4))
    grid = figure.add_gridspec(2, 2, height_ratios=[1, 1.2], hspace=.55, wspace=.12)
    full_ax = figure.add_subplot(grid[0, :])
    start_ax = figure.add_subplot(grid[1, 0])
    end_ax = figure.add_subplot(grid[1, 1], sharey=start_ax)
    figure.patch.set_facecolor("#171c27")
    for axis in (full_ax, start_ax, end_ax):
        axis.set_facecolor("#171c27")
        axis.tick_params(colors="#9ba8bb", labelsize=8)
        for spine in axis.spines.values():
            spine.set_color("#354154")
        axis.grid(alpha=.14)

    positions, envelope = _downsample_envelope(audio)
    full_ax.fill_between(positions / sr, envelope, -envelope, color="#56c5b5", alpha=.72)
    for word in words:
        full_ax.axvspan(word["start"], word["end"], color="#f0b44b", alpha=.14)
    full_ax.axvspan(0, edge_sec, color=start_color, alpha=.5)
    full_ax.axvspan(duration - edge_sec, duration, color=end_color, alpha=.5)
    full_ax.set_xlim(0, duration)
    full_ax.set_title("Whole clip · amber = Whisper words · coloured bars = judged edges",
                      color="#d8e0ec", fontsize=9, loc="left")
    full_ax.set_xlabel("Time in clip (s)", color="#9ba8bb", fontsize=8)

    for axis, lo, hi, color, title, boundary in (
        (start_ax, 0.0, zoom, start_color, f"Start of clip (first {zoom:.2f} s)", 0.0),
        (end_ax, duration - zoom, duration, end_color, f"End of clip (last {zoom:.2f} s)", duration),
    ):
        first = int(lo * sr)
        last = min(len(audio), int(hi * sr))
        times = np.arange(first, last) / sr
        axis.plot(times, audio[first:last], color="#56c5b5", lw=.8)
        for word in words:
            if word["end"] > lo and word["start"] < hi:
                axis.axvspan(max(word["start"], lo), min(word["end"], hi),
                             color="#f0b44b", alpha=.2)
        if lo <= 0:
            axis.axvspan(0, edge_sec, color=color, alpha=.5)
        else:
            axis.axvspan(duration - edge_sec, duration, color=color, alpha=.5)
        axis.axvline(boundary, color="white", ls="--", lw=1)
        axis.set_xlim(lo, hi)
        axis.set_title(title, color="#d8e0ec", fontsize=9, loc="left")
        axis.set_xlabel("Time in clip (s)", color="#9ba8bb", fontsize=8)
    end_ax.tick_params(labelleft=False)
    start_ax.set_ylabel("Amplitude", color="#9ba8bb", fontsize=8)
    return figure


def _edge_summary(rec: Dict[str, Any], side: str):
    risk = rec.get(f"{side}_risk")
    st.metric(f"{side.title()} edge risk", "—" if risk is None else f"{risk:.2f}")
    depth = rec.get(f"{side}_depth_db")
    if depth is not None:
        trend = rec.get(f"{side}_trend_db")
        trend_txt = "" if trend is None else f" · trend {trend:+.1f} dB"
        st.caption(
            f"Acoustic: {depth:.1f} dB below speech{trend_txt} · risk "
            f"{rec.get(f'{side}_acoustic_risk', 0):.2f}"
        )
    if rec.get(f"{side}_vad_risk") is not None:
        st.caption(
            f"VAD: speech p={rec.get(f'{side}_vad_prob', 0):.2f} · "
            f"risk {rec[f'{side}_vad_risk']:.2f}"
        )
    if rec.get(f"{side}_whisper_risk") is not None:
        st.caption(
            f"Whisper: word {rec[f'{side}_word_gap_sec']:.2f} s from the edge · "
            f"p={rec.get(f'{side}_word_prob', 0):.2f} · risk {rec[f'{side}_whisper_risk']:.2f}"
        )


def _render_detail(rec: Dict[str, Any], cfg: cc.CutSettings):
    st.markdown(
        f"{_badge(rec['verdict'])} &nbsp; **{html.escape(rec['file'])}**",
        unsafe_allow_html=True,
    )
    if rec["verdict"] == "ERROR":
        st.error(rec["reasons"][0] if rec.get("reasons") else "This file could not be read.")
        return

    audio, sr = rec.get("_audio"), rec.get("_sr")
    if audio is None or sr is None:
        file_path = Path(rec["file"]) if rec.get("file") else None
        if file_path is not None and file_path.is_file():
            try:
                audio, sr = cc.load_audio(file_path)
            except Exception as exc:  # noqa: BLE001
                st.warning(f"Could not load audio preview: {exc}")
                return
        else:
            st.info("Audio waveform preview is unavailable for this resumed record.")
            return
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.audio(_wav_bytes(audio, sr), format="audio/wav")
        listen_cols = st.columns(2)
        listen = min(1.0, len(audio) / sr / 2)
        n_listen = max(1, int(listen * sr)) if len(audio) else 0
        listen_cols[0].caption(f"Listen to the first {listen:.1f} s")
        listen_cols[0].audio(_wav_bytes(audio[:n_listen], sr), format="audio/wav")
        listen_cols[1].caption(f"Listen to the last {listen:.1f} s")
        listen_cols[1].audio(_wav_bytes(audio[len(audio) - n_listen:], sr), format="audio/wav")
    with right:
        metric_cols = st.columns(2)
        with metric_cols[0]:
            _edge_summary(rec, "start")
        with metric_cols[1]:
            _edge_summary(rec, "end")
        signals = ["acoustic"]
        if rec.get("used_vad"):
            signals.append("VAD")
        if rec.get("used_whisper"):
            signals.append("Whisper")
        noise_txt = (
            "" if rec.get("noise_floor_db") is None
            else f" · noise {rec['noise_floor_db']} dBFS (contrast {rec.get('contrast_db')} dB)"
        )
        st.caption(
            f"Duration {rec['duration_sec']:.2f} s · speech level "
            f"{'—' if rec.get('speech_level_db') is None else str(rec['speech_level_db']) + ' dBFS'}"
            f"{noise_txt} · {' + '.join(signals)}"
        )

    if rec.get("_audio") is not None and rec.get("speech_level_db") is not None:
        figure = _edge_figure(rec, cfg)
        st.pyplot(figure, use_container_width=True)
        plt.close(figure)

    if rec.get("first_word") or rec.get("last_word"):
        word_cols = st.columns(2)
        for column, label, key in (
            (word_cols[0], "First word heard", "first_word"),
            (word_cols[1], "Last word heard", "last_word"),
        ):
            column.markdown(f"**{label}**")
            column.markdown(
                "<div dir='rtl' style='text-align:right;font-size:1.25rem;padding:.4rem .7rem;"
                "border:1px solid rgba(128,128,128,.35);border-radius:8px'>"
                f"{html.escape(str(rec.get(key) or '—'))}</div>",
                unsafe_allow_html=True,
            )

    st.markdown("**Why**", help="Edges scoring at or above the review threshold are listed.")
    st.markdown(_reason_chips(rec.get("reasons") or []), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def _settings_from_ui() -> cc.CutSettings:
    with st.expander("Scoring settings (re-scores instantly, no re-transcription)"):
        defaults = cc.DEFAULT_SETTINGS
        cols = st.columns(3)
        flag_risk = cols[0].slider(
            "Flag at risk ≥", 0.05, 1.0, defaults.flag_risk, 0.05,
            help="Edges at or above this combined risk make the clip FLAG.",
            key="cut_checker_flag_risk",
        )
        review_risk = cols[1].slider(
            "Review at risk ≥", 0.0, 1.0, min(defaults.review_risk, flag_risk), 0.05,
            help="Between this and the flag threshold the clip is REVIEW.",
            key="cut_checker_review_risk",
        )
        gap = cols[2].slider(
            "Whisper gap tolerance (s)", 0.02, 0.4, defaults.whisper_gap_sec, 0.01,
            help="A word boundary closer to the clip edge than this raises Whisper risk.",
            key="cut_checker_whisper_gap",
        )
        cols = st.columns(3)
        w_acoustic = cols[0].slider(
            "Acoustic weight", 0.0, 1.0, defaults.w_acoustic, 0.05,
            help="Relative weight of acoustic evidence (renormalised over available signals).",
            key="cut_checker_w_acoustic",
        )
        w_vad = cols[1].slider(
            "VAD weight", 0.0, 1.0, defaults.w_vad, 0.05,
            help="Relative weight of Silero VAD edge speech probability.",
            key="cut_checker_w_vad",
        )
        w_whisper = cols[2].slider(
            "Whisper weight", 0.0, 1.0, defaults.w_whisper, 0.05,
            help="Relative weight of Whisper word-boundary proximity.",
            key="cut_checker_w_whisper",
        )
        cols = st.columns(2)
        pause_depth = cols[0].slider(
            "Clean edge needs ≥ dB below speech", 6.0, 30.0, defaults.pause_depth_db, 1.0,
            help="Absolute pause depth; noisy clips can also pass via the relative noise-floor check.",
            key="cut_checker_pause_depth",
        )
        full_risk = cols[1].slider(
            "Full risk at ≤ dB below speech", 0.0, 12.0, defaults.full_risk_db, 1.0,
            key="cut_checker_full_risk",
        )
    return cc.CutSettings(
        pause_depth_db=pause_depth,
        full_risk_db=min(full_risk, pause_depth - 1.0),
        whisper_gap_sec=gap,
        w_acoustic=w_acoustic,
        w_vad=w_vad,
        w_whisper=w_whisper,
        flag_risk=flag_risk,
        review_risk=min(review_risk, flag_risk),
    )


def render_cut_checker():
    st.title("Cut checker")
    st.caption(
        "Upload audio clips from anywhere and see whether each one was cut mid-word. "
        "Each edge is scored from the audio itself (level, trend, and click checks), "
        "optional Silero VAD edge speech probability, and optional Whisper word timestamps."
    )

    with st.container(border=True):
        files = st.file_uploader(
            "Audio clips", type=UPLOAD_TYPES, accept_multiple_files=True,
            key="cut_checker_files",
            help="WAV and FLAC always work; MP3/M4A and other formats may need ffmpeg.",
        )
        paths_text = st.text_area(
            "Or enter local clip / folder paths (one per line)",
            height=80,
            placeholder="C:\\Data\\segments\\clip_001.wav\nC:\\Data\\segments\\",
            key="cut_checker_paths",
            help="All audio files in listed folders will be included.",
        )
        local_inputs = [
            line.strip().strip('"').strip("'")
            for line in (paths_text or "").splitlines()
            if line.strip()
        ]
        option_cols = st.columns([1, 1, 1, 1])
        use_vad = option_cols[0].checkbox(
            "Cross-check with Silero VAD", value=True,
            help="Checks whether Silero VAD still hears speech at the clip edges.",
            key="cut_checker_use_vad",
        )
        use_whisper = option_cols[1].checkbox(
            "Cross-check with Whisper", value=True,
            help="Slower, but a word touching the edge adds supporting evidence.",
            key="cut_checker_use_whisper",
        )
        model_name = option_cols[2].selectbox(
            "Whisper model", ["tiny", "base", "small", "medium", "large-v3-turbo", "large-v3"], index=2,
            disabled=not use_whisper, key="cut_checker_model",
        )
        language_label = option_cols[3].selectbox(
            "Speech language", ["Arabic", "English", "Auto-detect"],
            disabled=not use_whisper, key="cut_checker_language",
            help="Auto-detection on very short clips can guess wrong; pick the language when you know it.",
        )
        language = {"Arabic": "ar", "English": "en", "Auto-detect": None}[language_label]
        resume = st.checkbox(
            "Resume from previous progress CSV (skip already judged)",
            value=True,
            key="cut_checker_resume",
            help="Writes each judged clip to a CSV immediately and skips already-judged clips if re-run on the same path.",
        )
        progress_csv = (
            cc.progress_csv_path(
                local_inputs,
                fallback_dir=Path(__file__).resolve().parent.parent / "metadata",
            )
            if local_inputs
            else None
        )
        if progress_csv is not None:
            st.caption(f"Progress CSV: `{progress_csv}`")
        run = st.button(
            "Check cuts", type="primary", disabled=not (files or local_inputs),
            key="cut_checker_run", use_container_width=True,
        )

    cfg = _settings_from_ui()

    if run and (files or local_inputs):
        local_files: List[Path] = []
        if local_inputs:
            try:
                local_files = _resolve_local_files(local_inputs)
            except (FileNotFoundError, ValueError) as exc:
                st.error(str(exc))
                local_files = []
                if not files:
                    return
        if files or local_files:
            st.session_state[STATE_KEY] = _run_checks(
                files, local_files, use_vad, use_whisper, model_name, language,
                cfg=cfg, progress_csv=progress_csv, resume=resume,
            )

    raw = st.session_state.get(STATE_KEY)
    if raw and st.button("Clear loaded clips", key="cut_checker_clear"):
        st.session_state.pop(STATE_KEY, None)
        st.session_state.pop("cut_checker_selected", None)
        st.rerun()
    if not raw:
        st.info("Upload one or more clips or enter a local clip/folder path, then press **Check cuts**.")
        return

    records = _score(raw, cfg)
    counts = {v: sum(r["verdict"] == v for r in records) for v in ("FLAG", "REVIEW", "OK", "ERROR")}

    metric_cols = st.columns(5)
    metric_cols[0].metric("Clips checked", len(records))
    metric_cols[1].metric("Flagged", counts["FLAG"])
    metric_cols[2].metric("Review", counts["REVIEW"])
    metric_cols[3].metric("OK", counts["OK"])
    metric_cols[4].metric("Unreadable", counts["ERROR"])
    if not any(r.get("used_vad") or r.get("used_whisper") for r in records):
        st.caption(
            "These results use the acoustic check only (no Silero VAD or Whisper). "
            "Tick Silero VAD or Whisper and re-run to add speech/word-boundary evidence."
        )

    filter_cols = st.columns([3, 1])
    shown_verdicts = filter_cols[0].multiselect(
        "Show", ["FLAG", "REVIEW", "OK", "ERROR"], default=["FLAG", "REVIEW", "ERROR"],
        key="cut_checker_filter",
    )
    sort_by_risk = filter_cols[1].toggle("Worst first", value=True, key="cut_checker_sort")
    visible = [(i, r) for i, r in enumerate(records) if r["verdict"] in shown_verdicts]
    if sort_by_risk:
        visible.sort(key=lambda item: -(item[1].get("risk") if item[1].get("risk") is not None else 2.0))

    if not visible:
        st.success("No clips match this filter.")
    else:
        frame = _results_frame([r for _, r in visible])
        st.dataframe(
            frame, hide_index=True, use_container_width=True,
            column_config={
                "Risk": st.column_config.ProgressColumn("Risk", min_value=0.0, max_value=1.0, format="%.2f"),
                "Start risk": st.column_config.ProgressColumn("Start risk", min_value=0.0, max_value=1.0, format="%.2f"),
                "End risk": st.column_config.ProgressColumn("End risk", min_value=0.0, max_value=1.0, format="%.2f"),
                "Duration (s)": st.column_config.NumberColumn(format="%.2f"),
                "Start dB below speech": st.column_config.NumberColumn(format="%.1f"),
                "End dB below speech": st.column_config.NumberColumn(format="%.1f"),
            },
        )

        st.markdown("#### Inspect a clip")
        record_ids = [i for i, _ in visible]
        chosen = st.selectbox(
            "Clip", record_ids, key="cut_checker_selected",
            format_func=lambda i: f"{records[i]['verdict']:<6} · {records[i]['file']}",
        )
        if chosen not in record_ids:
            chosen = record_ids[0]
        _render_detail(records[chosen], cfg)

    export_cols = st.columns(2)
    export_cols[0].download_button(
        "↓  Download report CSV", cc.to_csv_bytes(records),
        "cut_report.csv", "text/csv", key="cut_checker_csv", use_container_width=True,
    )
    export_cols[1].download_button(
        "↓  Download report JSON", cc.to_json_bytes(records),
        "cut_report.json", "application/json", key="cut_checker_json", use_container_width=True,
    )
