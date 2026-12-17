"""Quick transcribe page for Arabic Speech Corpus Studio.

Transcribes already-segmented audio with any of the five ASR engines and
shows the outputs side by side. It does not touch the pipeline, the review
CSVs or any metadata: audio in, text out.

Hook into app.py:
    from src.quick_transcribe_ui import render_quick_transcribe
    ...
    render_quick_transcribe()      # call it from your page dispatch
"""

import csv
import html
import io
import json
import mimetypes
import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st

from src import transcribe_clip as tc
from src import transcriber as asr_transcriber

STATE_KEY = "quick_transcribe_results"
ARABIC_RE = re.compile(r"[\u0600-\u06FF]")

ENGINE_LABELS = {
    "a": "Whisper · faster-whisper large-v3-turbo",
    "b": "Cohere Transcribe Arabic (local)",
    "c": "Gemma 4 audio (llama.cpp)",
    "d": "Gemini API (cloud)",
    "f": "Jais-ASR (local server)",
}
LANGUAGES = {
    "Auto-detect Arabic/English": "auto",
    "Arabic (including Arabic-English mix)": "ar",
    "English": "en",
}


def _engine_status():
    """Return {engine_key: (ready, message)} for every engine."""
    llama = (
        os.environ.get("LLAMA_CLI_PATH", "").strip()
        or shutil.which("llama-cli")
        or shutil.which("llama")
    )
    return {
        "a": (True, "Ready · needs an NVIDIA GPU (CUDA)"),
        "b": (True, "Ready · GPU or CPU"),
        "c": (
            bool(llama),
            "Ready · clips up to 30 s" if llama
            else "llama-cli not found (add to PATH or set LLAMA_CLI_PATH)",
        ),
        "d": asr_transcriber.gemini_setup_status(),
        "f": asr_transcriber.jais_asr_setup_status(),
    }


def _text_box(text):
    rtl = bool(ARABIC_RE.search(text or ""))
    return (
        f"<div style='direction:{'rtl' if rtl else 'ltr'};"
        f"text-align:{'right' if rtl else 'left'};font-size:1.2rem;line-height:1.8;"
        "padding:.55rem .7rem;border:1px solid rgba(128,128,128,.35);"
        f"border-radius:8px;white-space:pre-wrap'>{html.escape(text or '—')}</div>"
    )


def _gather_entries(uploads, path_text, workdir):
    """Save uploads into workdir and add any local files/folders."""
    entries, seen = [], set()
    for index, upload in enumerate(uploads or []):
        target = workdir / f"{index:03d}_{Path(upload.name).name}"
        payload = upload.getvalue()
        target.write_bytes(payload)
        entries.append({
            "name": upload.name, "path": target, "audio": payload,
            "mime": upload.type or mimetypes.guess_type(upload.name)[0] or "audio/wav",
            "engines": {},
        })
    for raw in (path_text or "").splitlines():
        raw = raw.strip().strip('"')
        if not raw:
            continue
        for found in tc.collect_files([str(Path(raw).expanduser())]):
            key = str(found.resolve())
            if key in seen:
                continue
            seen.add(key)
            entries.append({
                "name": found.name, "path": found, "audio": None,
                "mime": None, "engines": {},
            })
    return entries


def _transcribe(entries, selected, language, status):
    files = [entry["path"] for entry in entries]
    by_path = {str(entry["path"]): entry for entry in entries}
    engine_errors = {}
    for key in selected:
        name, runner = tc.ENGINES[key]
        status.write(f"Running {ENGINE_LABELS[key]} on {len(files)} clip(s)…")
        try:
            results = runner(files, language)
        except Exception as exc:  # one engine failing must not stop the others
            engine_errors[name] = str(exc)
            status.write(f"⚠ {name} skipped: {exc}")
            tc.free_gpu()
            continue
        for path, result in results.items():
            by_path[str(path)]["engines"][name] = result
    return engine_errors


def _export_json(state):
    payload = {
        entry["name"]: entry["engines"] for entry in state["entries"]
    }
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


def _export_csv(state):
    engine_names = [
        name for name, _ in tc.ENGINES.values()
        if any(name in entry["engines"] for entry in state["entries"])
    ]
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["file", *engine_names])
    for entry in state["entries"]:
        row = [entry["name"]]
        for name in engine_names:
            result = entry["engines"].get(name) or {}
            row.append(
                result.get("text") if result.get("text")
                else (f"[failed] {result['error']}" if result.get("error") else "")
            )
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8-sig")


def _show_results(state):
    entries = state["entries"]
    st.markdown(
        '<div class="cs-section-head"><h3>Transcripts</h3>'
        f'<span>{len(entries)} clip(s) · language: {html.escape(state["language"])}</span></div>',
        unsafe_allow_html=True,
    )
    for name, reason in state["engine_errors"].items():
        st.warning(f"**{name}** did not run: {reason}")

    download_cols = st.columns(2)
    download_cols[0].download_button(
        "↓  Download JSON", _export_json(state),
        file_name="quick_transcripts.json", mime="application/json",
        use_container_width=True, key="quick_dl_json",
    )
    download_cols[1].download_button(
        "↓  Download CSV", _export_csv(state),
        file_name="quick_transcripts.csv", mime="text/csv",
        use_container_width=True, key="quick_dl_csv",
    )

    for index, entry in enumerate(entries):
        with st.expander(entry["name"], expanded=len(entries) <= 3):
            if entry["audio"] is not None:
                st.audio(entry["audio"], format=entry["mime"] or "audio/wav")
            elif Path(entry["path"]).is_file():
                st.audio(str(entry["path"]))
            if not entry["engines"]:
                st.info("No engine produced output for this clip.")
            for _, (name, _) in sorted(tc.ENGINES.items()):
                result = entry["engines"].get(name)
                if result is None:
                    continue
                st.markdown(f"**{name.capitalize()}**")
                if result.get("error"):
                    st.error(result["error"])
                else:
                    st.markdown(_text_box(result.get("text")), unsafe_allow_html=True)


def render_quick_transcribe():
    st.markdown(
        """<section class="cs-hero">
          <div class="cs-eyebrow">CORPUS STUDIO  /  QUICK TRANSCRIBE</div>
          <h1>Transcribe audio clips</h1>
          <p>Drop in already-segmented audio and get the spoken words back from one or
          more ASR engines. Nothing is written to the corpus, review CSVs or metadata.</p>
        </section>""",
        unsafe_allow_html=True,
    )

    status_map = _engine_status()
    ready_keys = [key for key in tc.ENGINES if status_map[key][0]]

    left, right = st.columns([1.85, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown(
                '<div class="cs-panel-title"><span class="cs-icon">↗</span> Audio clips</div>'
                '<p class="cs-panel-sub">Upload clips, or give local file/folder paths (one per line).</p>',
                unsafe_allow_html=True,
            )
            uploads = st.file_uploader(
                "Audio files",
                type=[ext.lstrip(".") for ext in sorted(tc.AUDIO_EXTS)],
                accept_multiple_files=True,
                key="quick_uploads",
            )
            path_text = st.text_area(
                "Local file or folder paths",
                height=80,
                placeholder="C:\\Data\\segments\\clip_001.wav\nC:\\Data\\segments\\",
                key="quick_paths",
            )

            st.divider()
            st.markdown(
                '<div class="cs-panel-title"><span class="cs-icon">⚙</span> Engines</div>'
                '<p class="cs-panel-sub">Pick one or more engines, or run every engine that is ready.</p>',
                unsafe_allow_html=True,
            )
            use_all = st.checkbox(
                "Use all available engines", value=False, key="quick_all"
            )
            chosen = st.multiselect(
                "Engines",
                ready_keys,
                default=["a"] if "a" in ready_keys else ready_keys[:1],
                format_func=lambda key: ENGINE_LABELS[key],
                disabled=use_all,
                key="quick_engines",
            )
            language_label = st.selectbox(
                "Speech language", list(LANGUAGES), key="quick_language"
            )
            run_clicked = st.button(
                "▶  Transcribe", type="primary", use_container_width=True,
                key="quick_run",
            )

    with right:
        with st.container(border=True):
            st.markdown(
                '<div class="cs-panel-title"><span class="cs-icon">◎</span> Engine status</div>'
                '<p class="cs-panel-sub">Engines that are not set up are skipped.</p>',
                unsafe_allow_html=True,
            )
            for key in tc.ENGINES:
                ready, message = status_map[key]
                st.markdown(f"{'🟢' if ready else '⚪'} **{ENGINE_LABELS[key]}**")
                st.caption(message)
            st.caption(
                "Audio is converted to mono 16 kHz automatically. Gemma 4 rejects "
                "clips longer than 30 seconds; Gemini sends audio to Google."
            )

    if run_clicked:
        selected = ready_keys if use_all else chosen
        if not selected:
            st.error("Select at least one engine.")
        else:
            with tempfile.TemporaryDirectory() as tmp:
                entries = _gather_entries(uploads, path_text, Path(tmp))
                if not entries:
                    st.error("Upload at least one audio file or enter a valid path.")
                else:
                    language = LANGUAGES[language_label]
                    with st.status("Transcribing…", expanded=True) as status:
                        try:
                            engine_errors = _transcribe(entries, selected, language, status)
                            status.update(label="Transcription finished", state="complete")
                        except Exception as exc:
                            status.update(label="Transcription failed", state="error")
                            st.exception(exc)
                            engine_errors = None
                    if engine_errors is not None:
                        st.session_state[STATE_KEY] = {
                            "entries": entries,
                            "engine_errors": engine_errors,
                            "language": language,
                            "ran_at": datetime.now().isoformat(timespec="seconds"),
                        }

    state = st.session_state.get(STATE_KEY)
    if state:
        _show_results(state)
