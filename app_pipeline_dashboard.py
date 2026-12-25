"""Arabic Speech Corpus Studio: pipeline, segment review, and CSV export."""

import io
import html
import base64
import json
import sys
import csv
import hashlib
import math
import re
import tempfile
import time
from difflib import SequenceMatcher
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import soundfile as sf
import streamlit as st
import streamlit.components.v1 as components
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

from src import review_store as rs
from src import transcriber as asr_transcriber
from src.pipeline import collect_segment_files, run_pipeline, run_segmented_pipeline
from src.quick_transcribe_ui import render_quick_transcribe
from src.cut_checker import load_audio as load_cut_audio
from src.cut_checker_ui import render_cut_checker
from src.Repetitions import render_repetitions
from src.snr_estimator import (
    EXPECTED_SAMPLE_RATE,
    FRAME_SIZE_SAMPLES,
    SPEECH_MARGIN_DB,
    estimate_snr_for_audio,
    estimate_wada_snr,
    frame_energy_profile,
    prepare_audio,
)

META = PROJECT_ROOT / "metadata"
LABELS = ["speech", "music", "mixed"]
QUALITIES = ["", "clean", "noisy"]
VOTE_STATUSES = ["needs_review", "insufficient_models", "accepted"]

st.set_page_config(
    page_title="Arabic Speech Corpus Studio",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """<style>
    :root {
        --cs-bg: #10131b;
        --cs-panel: #171c27;
        --cs-panel-2: #1d2431;
        --cs-line: rgba(168, 183, 205, .15);
        --cs-text: #edf1f7;
        --cs-muted: #9ba8bb;
        --cs-accent: #e15b70;
        --cs-accent-2: #f08a72;
        --cs-teal: #56c5b5;
    }
    .stApp { background: radial-gradient(ellipse at 72% -12%, rgba(91, 106, 150, .18), transparent 38%), var(--cs-bg); }
    .block-container { max-width: 1500px; padding-top: 1.55rem; padding-bottom: 3rem; }
    h1, h2, h3 { letter-spacing: -.035em; }
    h1 { font-size: 2.25rem !important; font-weight: 760 !important; }
    h2 { font-weight: 700 !important; }
    [data-testid="stCaptionContainer"] p { color: var(--cs-muted); }

    /* Sidebar: quieter navigation, stronger identity and compact stats */
    section[data-testid="stSidebar"] { background: #111620; border-right: 1px solid var(--cs-line); }
    section[data-testid="stSidebar"] > div { padding-top: 1.4rem; }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .52rem .65rem; border-radius: 9px; }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: rgba(255,255,255,.055); }
    section[data-testid="stSidebar"] [data-testid="stMetric"] { background: #1a2230; border: 1px solid var(--cs-line); border-radius: 12px; padding: .7rem; }
    section[data-testid="stSidebar"] [data-testid="stMetricLabel"] { font-size: .72rem; }
    section[data-testid="stSidebar"] [data-testid="stMetricValue"] { font-size: 1.45rem; font-weight: 750; }

    /* Forms and controls */
    [data-testid="stForm"] { background: transparent; border: 0; padding: 0; }
    div[data-baseweb="input"] > div, div[data-baseweb="select"] > div,
    div[data-baseweb="textarea"] > div { background: #202838; border: 1px solid #354154; border-radius: 10px; }
    .stTextInput input, .stTextArea textarea, .stNumberInput input { color: var(--cs-text); }
    div[data-baseweb="input"] > div:focus-within, div[data-baseweb="select"] > div:focus-within,
    div[data-baseweb="textarea"] > div:focus-within { border-color: var(--cs-accent); box-shadow: 0 0 0 1px var(--cs-accent); }
    .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
        min-height: 2.8rem; border-radius: 10px; font-weight: 650; transition: all .16s ease;
    }
    .stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"] {
        background: linear-gradient(110deg, #d94f68, #e76e70); border: 0; color: white;
        box-shadow: 0 7px 18px rgba(217,79,104,.18);
    }
    .stButton > button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
        transform: translateY(-1px); box-shadow: 0 10px 24px rgba(217,79,104,.27);
    }
    .stDownloadButton > button { background: #202a39; border: 1px solid #3b4a60; }
    [data-testid="stExpander"] { border: 1px solid var(--cs-line); border-radius: 12px; background: rgba(255,255,255,.018); }
    [data-testid="stAudio"] { border-radius: 12px; }
    [data-testid="stMetric"] { background: linear-gradient(145deg, #1b2330, #171d28); border: 1px solid var(--cs-line); border-radius: 13px; padding: .85rem 1rem; }
    [data-testid="stMetricLabel"] { color: var(--cs-muted); }
    [data-testid="stMetricValue"] { font-weight: 750; }
    [data-testid="stProgress"] > div > div { background: linear-gradient(90deg, var(--cs-accent), var(--cs-accent-2)); }
    div[data-testid="stDataFrame"] { border: 1px solid var(--cs-line); border-radius: 10px; overflow: hidden; }
    hr { border-color: var(--cs-line); }

    /* Pipeline dashboard components */
    .cs-eyebrow { color: #f08a9a; text-transform: uppercase; letter-spacing: .16em; font-size: .70rem; font-weight: 750; margin-bottom: .55rem; }
    .cs-hero { position: relative; overflow: hidden; padding: 1.65rem 1.8rem; border: 1px solid rgba(183,194,216,.17); border-radius: 20px;
        background: linear-gradient(115deg, rgba(39,48,68,.98), rgba(26,32,47,.96) 58%, rgba(58,38,55,.92)); margin: .1rem 0 1.4rem; }
    .cs-hero:after { content: ''; position: absolute; width: 290px; height: 290px; right: -80px; top: -145px; border-radius: 50%; background: radial-gradient(circle, rgba(225,91,112,.25), transparent 68%); }
    .cs-hero h1 { font-size: 2.15rem !important; margin: 0 0 .4rem 0; line-height: 1.12; }
    .cs-hero p { color: #b7c1d1; max-width: 760px; margin: 0; font-size: .96rem; }
    .cs-hero-meta { display: flex; gap: .55rem; flex-wrap: wrap; margin-top: 1.05rem; }
    .cs-chip { display: inline-flex; align-items: center; gap: .4rem; border: 1px solid rgba(190,203,225,.2); background: rgba(255,255,255,.055); color: #d8e0ec; padding: .35rem .65rem; border-radius: 999px; font-size: .74rem; }
    .cs-section-head { display:flex; align-items:center; justify-content:space-between; gap:1rem; margin: 1.35rem 0 .75rem; }
    .cs-section-head h3 { margin:0; font-size:1.08rem; font-weight:720; }
    .cs-section-head span { color:var(--cs-muted); font-size:.78rem; }
    .cs-stepper { display:grid; grid-template-columns: repeat(6, minmax(0,1fr)); gap:.55rem; margin:.2rem 0 1.45rem; }
    .cs-step { min-width:0; position:relative; padding:.8rem .7rem .75rem; border:1px solid var(--cs-line); border-radius:12px; background:linear-gradient(145deg, #1b2330, #171d28); }
    .cs-step-top { display:flex; align-items:center; gap:.48rem; margin-bottom:.48rem; }
    .cs-step-num { width:1.55rem; height:1.55rem; display:grid; place-items:center; border-radius:8px; background:rgba(225,91,112,.14); color:#ff9aaa; font-size:.68rem; font-weight:800; }
    .cs-step-name { color:#e8edf5; font-weight:700; font-size:.77rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    .cs-step-desc { color:#94a1b4; font-size:.68rem; line-height:1.4; min-height:2.1em; }
    .cs-step-bar { height:3px; border-radius:4px; margin-top:.65rem; background:linear-gradient(90deg, var(--cs-accent), rgba(225,91,112,.13)); }
    .cs-panel-title { display:flex; align-items:center; gap:.65rem; margin:0 0 .25rem; color:#eef2f8; font-size:1.08rem; font-weight:730; }
    .cs-panel-sub { color:var(--cs-muted); font-size:.8rem; margin:0 0 1.1rem; }
    .cs-icon { display:inline-grid; place-items:center; width:2rem; height:2rem; border-radius:9px; background:rgba(225,91,112,.14); color:#ff9aaa; font-size:1rem; }
    .cs-info-panel { padding:1rem 1.05rem; border:1px solid var(--cs-line); border-radius:14px; background:linear-gradient(145deg, rgba(31,41,57,.92), rgba(23,29,41,.95)); margin-bottom:.8rem; }
    .cs-info-title { color:#e8edf5; font-size:.84rem; font-weight:720; margin-bottom:.3rem; }
    .cs-info-copy { color:#9ba8bb; font-size:.76rem; line-height:1.55; }
    .cs-info-kicker { color:#f08a9a; font-size:.66rem; font-weight:800; text-transform:uppercase; letter-spacing:.13em; margin-bottom:.45rem; }
    .cs-result-banner { border:1px solid rgba(86,197,181,.28); background:linear-gradient(110deg, rgba(31,100,91,.18), rgba(28,40,53,.85)); padding:1rem 1.15rem; border-radius:14px; margin:.8rem 0 1rem; }
    .cs-result-banner strong { color:#8ee0d1; }
    .rtl { direction:rtl; text-align:right; font-size:1.18rem; line-height:1.95; padding:.9rem 1rem; border:1px solid var(--cs-line); border-radius:10px; white-space:pre-wrap; background:rgba(255,255,255,.035); }
    textarea { direction:rtl; text-align:right; font-size:1.12rem; line-height:1.8; }
    @media (max-width: 1100px) { .cs-stepper { grid-template-columns:repeat(3,minmax(0,1fr)); } }
    @media (max-width: 700px) { .block-container { padding-top:1rem; } .cs-hero { padding:1.2rem; } .cs-hero h1 { font-size:1.65rem !important; } .cs-stepper { grid-template-columns:repeat(2,minmax(0,1fr)); } }
    </style>""",
    unsafe_allow_html=True,
)


def _videos():
    return rs.list_videos(META)


def _vote_reasons(clip):
    reasons = clip.get("vote_reasons") or []
    if isinstance(reasons, str):
        reasons = [reasons]
    return [str(reason) for reason in reasons if reason]


def _reason_badges(reasons):
    if isinstance(reasons, str):
        reasons = [reasons]
    badges = "".join(
        "<span style='display:inline-block;margin:.12rem .2rem .12rem 0;"
        "padding:.2rem .5rem;border:1px solid rgba(225,91,112,.35);"
        "border-radius:999px;background:rgba(225,91,112,.1);color:#ffb3bf;font-size:.76rem'>"
        f"{html.escape(str(reason).replace('_', ' '))}</span>"
        for reason in (reasons or [])
    )
    return badges or "<span style='color:#9ba8bb'>No specific flags</span>"


def _vote_preview_html(slots):
    if not slots:
        return "<span style='color:#9ba8bb'>No model transcripts are available to vote.</span>"
    pieces = []
    for slot in slots:
        token = slot.get("consensus_token")
        resolved = bool(slot.get("resolved"))
        support = slot.get("support", 0)
        eligible = slot.get("eligible", 0)
        alternatives = slot.get("alternatives", [])
        choices = " · ".join(
            f"{choice.get('token') or '∅'}: {choice.get('votes', 0)}"
            for choice in alternatives
        )
        if token is None:
            if resolved:
                pieces.append(
                    "<span title='Majority omitted this position' style='color:#8692a5;"
                    "border-bottom:1px dashed #8692a5'>〔omitted〕</span>"
                )
            else:
                pieces.append(
                    f"<span title='{html.escape(choices)}' style='color:#ff9aaa;"
                    "background:rgba(225,91,112,.16);padding:.08rem .2rem;border-radius:4px'>"
                    f"〔{html.escape(choices or 'unresolved word')}〕</span>"
                )
            continue
        color = "#8ee0d1" if resolved else "#ffd27a"
        background = "rgba(86,197,181,.10)" if resolved else "rgba(240,180,75,.18)"
        pieces.append(
            f"<span title='{html.escape(str(support) + '/' + str(eligible) + ' votes · ' + choices)}' "
            f"style='color:{color};background:{background};padding:.08rem .14rem;"
            f"border-radius:4px'>{html.escape(str(token))}</span>"
        )
    return (
        "<div dir='rtl' style='text-align:right;font-size:1.2rem;line-height:2;"
        "padding:.65rem .8rem;border:1px solid rgba(128,128,128,.35);border-radius:8px'>"
        + " ".join(pieces)
        + "</div>"
    )


def _rebuild_vote_draft(text_key, resolution_key, vote_slots):
    resolutions = st.session_state.get(resolution_key, {})
    proposed_words = []
    for index, slot in enumerate(vote_slots):
        if slot.get("resolved"):
            token = slot.get("consensus_raw_token") or slot.get("consensus_token") or ""
        elif index in resolutions:
            token = resolutions[index].get("text", "")
        else:
            # Keep the proposal readable while unresolved words still show a
            # model's leading choice. The word remains visibly marked as a
            # conflict in the proposal above.
            token = slot.get("leading_raw_token") or slot.get("leading_token") or ""
        proposed_words.extend(str(token).split())
    st.session_state[text_key] = " ".join(proposed_words)


def _apply_vote_choice(text_key, resolution_key, slot_index, token, vote_slots):
    resolutions = st.session_state.setdefault(resolution_key, {})
    slot = vote_slots[slot_index]
    raw_token = (slot.get("alternative_raw_tokens") or {}).get(token, token)
    resolutions[slot_index] = {"text": raw_token or ""}
    st.session_state[f"word_resolution_error_{resolution_key}"] = ""
    _rebuild_vote_draft(text_key, resolution_key, vote_slots)


def _apply_vote_choice_widget(text_key, resolution_key, slot_index, choice_key, alternative_map, vote_slots):
    choice = st.session_state.get(choice_key)
    if choice in (None, "Choose an option…", "Type a corrected word"):
        return
    _apply_vote_choice(
        text_key, resolution_key, slot_index,
        alternative_map.get(choice, ""), vote_slots,
    )


def _apply_custom_vote_word(text_key, resolution_key, slot_index, choice_key, input_key, vote_slots):
    if st.session_state.get(choice_key) != "Type a corrected word":
        return
    value = str(st.session_state.get(input_key) or "").strip()
    if len(value.split()) != 1:
        st.session_state[f"word_resolution_error_{resolution_key}"] = (
            "Enter one word; the final transcript updates when the correction is a single word."
            if value else ""
        )
        return
    _apply_vote_choice(text_key, resolution_key, slot_index, value, vote_slots)


def _vote_proposal_controls(slots, segment_id, text_key, enabled=True):
    """Render the vote sentence as clickable word cells and resolve conflicts inline."""
    if not slots:
        st.markdown(_vote_preview_html(slots), unsafe_allow_html=True)
        return

    selected_slot_key = f"selected_word_conflict_{segment_id}"
    resolution_key = f"word_resolutions_{segment_id}"
    st.session_state.setdefault(resolution_key, {})
    with st.container(border=True):
        for row_start in range(0, len(slots), 8):
            row = slots[row_start:row_start + 8]
            columns = st.columns(len(row))
            # Arabic is read right-to-left, so the first word in each row is
            # placed in its rightmost cell.
            for column, (slot_index, slot) in zip(
                reversed(columns), enumerate(row, start=row_start)
            ):
                token = slot.get("consensus_token")
                if slot.get("resolved"):
                    shown = token if token is not None else "〔omitted〕"
                    color = "#8ee0d1" if token is not None else "#8692a5"
                    with column.container(key=f"consensus_word_{segment_id}_{slot_index}"):
                        st.markdown(
                            f"<div data-consensus-slot='{slot_index}' dir='rtl' "
                            f"style='text-align:center;color:{color};padding:.45rem .15rem'>"
                            f"{html.escape(str(shown))}</div>",
                            unsafe_allow_html=True,
                        )
                    continue

                alternatives = slot.get("alternatives", [])
                raw_alternatives = slot.get("alternative_raw_tokens") or {}
                alternative_tokens = [
                    str(raw_alternatives.get(item.get("token"), item.get("token")) or "∅")
                    for item in alternatives
                ]
                button_label = "〔" + " / ".join(alternative_tokens) + "〕"
                votes_help = " · ".join(
                    f"{model}: {value or '∅'}"
                    for model, value in (slot.get("model_tokens") or {}).items()
                )
                with column.container(key=f"consensus_word_{segment_id}_{slot_index}"):
                    if st.button(
                        button_label,
                        key=f"select_conflict_{segment_id}_{slot_index}",
                        type="primary" if st.session_state.get(selected_slot_key) == slot_index else "secondary",
                        use_container_width=True,
                        disabled=not enabled,
                        help=votes_help or "Click to resolve this word.",
                    ):
                        st.session_state[selected_slot_key] = slot_index

    unresolved_slots = [
        (index, slot) for index, slot in enumerate(slots)
        if not slot.get("resolved")
    ]
    if not unresolved_slots:
        return

    selected_slot_index = st.session_state.get(selected_slot_key)
    slot_by_index = dict(enumerate(slots))
    if selected_slot_index not in slot_by_index or slot_by_index[selected_slot_index].get("resolved"):
        st.caption("Click a highlighted word in the proposal above to choose its replacement.")
        return

    selected_slot = slot_by_index[selected_slot_index]
    st.caption(
        f"Word {selected_slot_index + 1} · " + " · ".join(
            f"{model}: {token or '∅'}"
            for model, token in (selected_slot.get("model_tokens") or {}).items()
        )
    )
    alternative_map = {}
    for alternative in selected_slot.get("alternatives", []):
        token = alternative.get("token")
        raw_token = (selected_slot.get("alternative_raw_tokens") or {}).get(token, token)
        label = (
            f"Use ‘{raw_token}’ ({alternative.get('votes', 0)} vote(s))"
            if token else f"Omit this word ({alternative.get('votes', 0)} vote(s))"
        )
        alternative_map[label] = token
    choice_placeholder = "Choose an option…"
    choice_labels = [choice_placeholder, *alternative_map, "Type a corrected word"]
    choice_key = f"conflict_choice_{segment_id}_{selected_slot_index}"
    if (
        choice_key in st.session_state
        and selected_slot_index not in st.session_state[resolution_key]
        and st.session_state.get(choice_key) != "Type a corrected word"
    ):
        # Older app sessions may have initialized this widget to the first
        # alternative. Reset uncommitted choices so selecting that option now
        # triggers its on_change callback immediately.
        st.session_state[choice_key] = choice_placeholder
    st.selectbox(
        "Choose a model word or enter a correction",
        choice_labels,
        key=choice_key,
        disabled=not enabled,
        on_change=_apply_vote_choice_widget,
        args=(text_key, resolution_key, selected_slot_index, choice_key, alternative_map, slots),
    )
    if st.session_state.get(choice_key) == "Type a corrected word":
        input_key = f"conflict_custom_word_{segment_id}_{selected_slot_index}"
        st.text_input(
            "Correct word",
            key=input_key,
            placeholder="Enter one word",
            disabled=not enabled,
            on_change=_apply_custom_vote_word,
            args=(text_key, resolution_key, selected_slot_index, choice_key, input_key, slots),
        )
    resolution_error = st.session_state.get(f"word_resolution_error_{resolution_key}")
    if resolution_error:
        st.warning(resolution_error)
    saved_resolution = st.session_state[resolution_key].get(selected_slot_index)
    if saved_resolution is not None:
        st.caption(
            f"Final transcript updated with: {saved_resolution.get('text') or 'omitted'}"
        )
    st.caption(
        "Choosing a word updates the Final transcript box immediately. "
        "Use Save & next to commit your transcript review."
    )


@st.fragment
def _render_vote_and_final_transcript(
    slots, segment_id, text_key, enabled, review_route, vote_status,
    has_timing_matches=False,
):
    """Keep word-choice reruns local so the audio player continues playing."""
    st.markdown("**Equal-weight consensus proposal · normalized words**")
    _vote_proposal_controls(slots, segment_id, text_key, enabled=enabled)
    if has_timing_matches:
        st.caption(
            "The word currently heard is highlighted here when its Whisper timing "
            "matches Model A's aligned word. Unmatched words remain unmarked."
        )
    st.text_area(
        "Final transcript" if review_route == "Transcript issues" else "Final transcript (read-only in quality route)",
        key=text_key,
        height=150,
        disabled=review_route != "Transcript issues",
    )
    if review_route == "Transcript issues" and vote_status != "accepted":
        st.caption(
            "This draft contains only words with a strict majority of successful model outputs. "
            "Fill in unresolved words from the audio or choose a complete model transcript before saving."
        )
def _vote_table_rows(slots):
    rows = []
    for index, slot in enumerate(slots or [], start=1):
        model_tokens = slot.get("model_tokens") or {}
        alternatives = slot.get("alternatives") or []
        rows.append({
            "Word slot": index,
            "Vote": slot.get("consensus_token") or "∅",
            "Resolved": "Yes" if slot.get("resolved") else "Conflict",
            "Support": f"{slot.get('support', 0)}/{slot.get('eligible', 0)}",
            "Alternatives": " · ".join(
                f"{choice.get('token') or '∅'} ({choice.get('votes', 0)})"
                for choice in alternatives
            ),
            **{f"Model {model}": model_tokens.get(model) or "∅" for model in "ABCDEF"},
        })
    return rows


def _reset_review_position():
    st.session_state["review_pos"] = 0


def _audio_bytes(path: Path, start: float = None, end: float = None):
    # Seek into the source WAV so reviewing one short cut never loads a
    # multi-hour recording into memory.
    with sf.SoundFile(str(path), mode="r") as source:
        sr = source.samplerate
        left = max(0, int((start or 0.0) * sr))
        right = source.frames if end is None else min(source.frames, int(end * sr))
        source.seek(left)
        audio = source.read(max(0, right - left), dtype="float32", always_2d=False)
    if not len(audio):
        return None
    buffer = io.BytesIO()
    sf.write(buffer, audio, sr, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def _consensus_slot_times(whisper_words, vote_slots, segment_id, clip_start_sec=0.0):
    """Map exact Whisper/Model-A token matches to relative consensus slot times."""
    if not whisper_words or not vote_slots:
        return []

    from src.normalizer import normalize_with_flags

    timed_tokens = []
    for word in whisper_words:
        text = str(word.get("text") or "")
        normalized, _ = normalize_with_flags(text, language="ar")
        if not normalized:
            continue
        try:
            start = float(word["start_sec"]) - float(clip_start_sec)
            end = float(word["end_sec"]) - float(clip_start_sec)
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start:
            continue
        timed_tokens.extend((token, start, end) for token in normalized.split())

    comparison_tokens = []
    token_slots = []
    for slot_index, slot in enumerate(vote_slots):
        model_a_token = (slot.get("model_tokens") or {}).get("A")
        if model_a_token is None and slot.get("resolved"):
            model_a_token = slot.get("consensus_token")
        if model_a_token is None:
            comparison_tokens.append(f"__unmatched_slot_{slot_index}__")
            token_slots.append(slot_index)
            continue
        for token in str(model_a_token).split():
            comparison_tokens.append(token)
            token_slots.append(slot_index)

    matcher = SequenceMatcher(
        None,
        [token for token, _, _ in timed_tokens],
        comparison_tokens,
        autojunk=False,
    )
    intervals = {}
    for source_start, target_start, size in matcher.get_matching_blocks():
        for offset in range(size):
            slot_index = token_slots[target_start + offset]
            _, start, end = timed_tokens[source_start + offset]
            bounds = intervals.setdefault(slot_index, [start, end])
            bounds[0] = min(bounds[0], start)
            bounds[1] = max(bounds[1], end)

    return [
        {
            "key": f"consensus_word_{segment_id}_{slot_index}",
            "start": round(bounds[0], 3),
            "end": round(bounds[1], 3),
        }
        for slot_index, bounds in sorted(intervals.items())
    ]


def _audio_player(payload: bytes, playback_rate: float, consensus_slot_times=None):
    """Render an accessible player that can mark consensus words without rerunning Streamlit."""
    encoded = base64.b64encode(payload).decode("ascii")
    rates = (0.75, 1.0, 1.25, 1.5, 2.0)
    selected_rate = playback_rate if playback_rate in rates else 1.0
    options = "".join(
        f'<option value="{rate}" {"selected" if rate == selected_rate else ""}>'
        f'{rate:g}×</option>'
        for rate in rates
    )
    slot_times_json = json.dumps(consensus_slot_times or [])
    components.html(
        f"""<div style="font:14px system-ui;color:#edf1f7;background:#171c27;
                    border:1px solid #354154;border-radius:10px;padding:8px">
          <audio id="clip-audio" controls preload="metadata" style="width:100%">
            <source src="data:audio/wav;base64,{encoded}" type="audio/wav">
          </audio>
          <label for="speed" style="display:flex;align-items:center;gap:8px;margin-top:4px">
            Playback speed
            <select id="speed" aria-label="Playback speed" style="padding:4px 8px">
              {options}
            </select>
          </label>
        </div>
        <script>
          const player = document.getElementById("clip-audio");
          const speed = document.getElementById("speed");
          const consensusSlotTimes = {slot_times_json};
          player.playbackRate = Number(speed.value);
          speed.addEventListener("change", () => player.playbackRate = Number(speed.value));
          const updateConsensusHighlight = () => {{
            if (!consensusSlotTimes.length) return;
            try {{
              const parentDocument = window.parent.document;
              let style = parentDocument.getElementById("consensus-audio-highlight-style");
              if (!style) {{
                style = parentDocument.createElement("style");
                style.id = "consensus-audio-highlight-style";
                style.textContent = `
                  .audio-current-consensus-word {{ background:#e9b949!important;color:#171c27!important;font-weight:700!important;border-radius:4px!important; }}
                  .audio-current-consensus-slot button {{ outline:3px solid #e9b949!important; outline-offset:1px!important; }}
                `;
                parentDocument.head.appendChild(style);
              }}
              const current = player.currentTime;
              for (const item of consensusSlotTimes) {{
                const wrapper = parentDocument.querySelector(
                  `[class~="st-key-${{item.key}}"]`
                );
                if (!wrapper) continue;
                const active = current >= item.start && current <= item.end;
                const word = wrapper.querySelector("[data-consensus-slot]");
                if (word) word.classList.toggle("audio-current-consensus-word", active);
                wrapper.classList.toggle("audio-current-consensus-slot", active && !word);
              }}
            }} catch (_) {{ /* Keep playback working if the parent DOM is unavailable. */ }}
          }};
          player.addEventListener("timeupdate", updateConsensusHighlight);
          player.addEventListener("seeked", updateConsensusHighlight);
          player.addEventListener("play", updateConsensusHighlight);
          player.addEventListener("pause", updateConsensusHighlight);
          player.tabIndex = 0;
          player.addEventListener("keydown", event => {{
            if (event.code === "Space") {{
              event.preventDefault();
              if (player.paused) player.play(); else player.pause();
            }}
          }});
        </script>""",
        height=116,
    )


def _review_export_bytes(path: Path) -> bytes:
    """Export review data with explicit, separate transcript and audio statuses."""
    header_names = {
        "status": "corpus_status",
        "review_status": "transcript_review_status",
        "quality_check_status": "audio_quality_check_status",
        "quality_checked_by": "audio_quality_checked_by",
        "quality_checked_at": "audio_quality_checked_at",
        "quality_flags_json": "audio_quality_flags_json",
        "normalization_flags_json": "transcript_normalization_flags_json",
    }
    with open(path, "r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        output = io.StringIO(newline="")
        fieldnames = [header_names.get(name, name) for name in (reader.fieldnames or [])]
        writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in reader:
            writer.writerow({
                header_names.get(name, name): value
                for name, value in row.items()
                if name is not None
            })
    return output.getvalue().encode("utf-8-sig")


@st.cache_data(show_spinner=False)
def _waveform_envelope(path_str: str, modified_ns: int, points: int):
    with sf.SoundFile(path_str) as source:
        sample_rate = source.samplerate
        frame_count = len(source)
        frames_per_bin = max(1, math.ceil(frame_count / points))
        amplitudes = []
        times = []
        for bin_start in range(0, frame_count, frames_per_bin):
            chunk = source.read(frames_per_bin, dtype="float32", always_2d=True)
            if not len(chunk):
                break
            amplitudes.append(float(np.max(np.abs(chunk))))
            times.append((bin_start + len(chunk) / 2) / sample_rate)

    return times, amplitudes, frame_count / sample_rate


def _timeline_figure(path: Path, start: float, end: float, points: int = 1400):
    """Draw a downsampled full-recording waveform with the current clip highlighted."""
    times, amplitudes, duration = _waveform_envelope(
        str(path), path.stat().st_mtime_ns, points
    )
    if not amplitudes:
        return None
    figure, axis = plt.subplots(figsize=(12, 1.8))
    axis.fill_between(times, amplitudes, [-value for value in amplitudes], color="#56c5b5", alpha=.72)
    axis.axvspan(start, end, color="#e15b70", alpha=.34, label="Current segment")
    axis.set_xlim(0, duration)
    axis.set_xlabel("Recording time (seconds)")
    axis.set_ylabel("Amplitude")
    axis.grid(alpha=.16)
    axis.legend(loc="upper right", frameon=False)
    figure.tight_layout()
    return figure


def _wada_snr(path: Path, start: float, end: float):
    """Estimate WADA SNR for a short source-audio span without writing a WAV."""
    with sf.SoundFile(str(path), mode="r") as source:
        sr = source.samplerate
        left = max(0, int(start * sr))
        right = min(source.frames, int(end * sr))
        source.seek(left)
        samples = source.read(max(0, right - left), dtype="float64", always_2d=False)
    value = estimate_wada_snr(samples)
    return None if value is None else round(float(value), 2)


def _save_reviewed_audio(video_id: str, segment_id: str, source_path: Path, start: float, end: float):
    """Write a corrected segment copy without changing the original WAV."""
    with sf.SoundFile(str(source_path), mode="r") as source:
        sr = source.samplerate
        first = max(0, int(start * sr))
        last = min(source.frames, int(end * sr))
        if last <= first:
            raise ValueError("The corrected segment contains no audio frames.")
        source.seek(first)
        samples = source.read(last - first, dtype="float32", always_2d=False)
    destination = PROJECT_ROOT / "data" / "reviewed_segments" / video_id / f"{segment_id}.wav"
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(destination), samples, sr, subtype="PCM_16")
    return destination.relative_to(PROJECT_ROOT).as_posix()


def _region_spectrogram(path: Path, regions, start: float, duration: float = 10.0):
    """Draw one short spectrogram with the saved region labels overlaid."""
    with sf.SoundFile(str(path), mode="r") as source:
        sr = source.samplerate
        first = max(0, int(start * sr))
        source.seek(first)
        audio = source.read(int(duration * sr), dtype="float32", always_2d=False)
    if len(audio) < 32:
        return None
    nperseg = min(1024, len(audio))
    frequencies, times, power = spectrogram(audio, fs=sr, nperseg=nperseg)
    db = 10 * np.log10(np.maximum(power, 1e-12))
    figure, axis = plt.subplots(figsize=(12, 4))
    axis.pcolormesh(times + start, frequencies, db, shading="auto", cmap="magma")
    colors = {"speech": "#22c55e", "silence": "#94a3b8", "music": "#a78bfa", "mixed": "#f59e0b"}
    finish = start + len(audio) / sr
    for region in regions:
        left = max(start, float(region.get("start_sec", 0)))
        right = min(finish, float(region.get("end_sec", 0)))
        if left >= right:
            continue
        label = str(region.get("label", "mixed"))
        axis.axvspan(left, right, color=colors.get(label, "#38bdf8"), alpha=0.15)
        axis.text((left + right) / 2, sr / 2, label, color="white", ha="center", va="top", fontsize=8)
    axis.set_ylim(0, min(8000, sr / 2))
    axis.set_xlabel("Time in recording (seconds)")
    axis.set_ylabel("Frequency (Hz)")
    axis.set_title("Spectrogram with classified region spans")
    figure.tight_layout()
    return figure


def _source_wav(video_id: str):
    metadata_path = META / f"{video_id}.json"
    if not metadata_path.exists():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        relative = metadata.get("audio_properties", {}).get("processed_file")
        path = PROJECT_ROOT / relative if relative else None
        return path if path and path.is_file() else None
    except (OSError, ValueError, TypeError):
        return None


def _render_pipeline():
    """Pipeline dashboard UI. Processing remains delegated to run_pipeline()."""
    # Hero / product identity
    st.markdown(
        """<section class="cs-hero">
          <div class="cs-eyebrow">CORPUS STUDIO  /  PROCESSING WORKSPACE</div>
          <h1>Build your labelled speech corpus</h1>
          <p>Transform a recording into structured, review-ready speech data. Configure the source, choose transcription settings, and run the complete processing workflow.</p>
          <div class="cs-hero-meta">
            <span class="cs-chip">✦ Arabic + English</span>
            <span class="cs-chip">◉ Dual-ASR processing</span>
            <span class="cs-chip">⌁ Human review ready</span>
          </div>
        </section>""",
        unsafe_allow_html=True,
    )

    st.markdown(
        """<div class="cs-section-head"><h3>Processing workflow</h3><span>Six stages · one integrated run</span></div>
        <div class="cs-stepper">
          <div class="cs-step"><div class="cs-step-top"><span class="cs-step-num">01</span><span class="cs-step-name">Ingest</span></div><div class="cs-step-desc">Source media and metadata</div><div class="cs-step-bar"></div></div>
          <div class="cs-step"><div class="cs-step-top"><span class="cs-step-num">02</span><span class="cs-step-name">Prepare</span></div><div class="cs-step-desc">Extract and prepare audio</div><div class="cs-step-bar"></div></div>
          <div class="cs-step"><div class="cs-step-top"><span class="cs-step-num">03</span><span class="cs-step-name">Classify</span></div><div class="cs-step-desc">Speech, music and mixed regions</div><div class="cs-step-bar"></div></div>
          <div class="cs-step"><div class="cs-step-top"><span class="cs-step-num">04</span><span class="cs-step-name">Segment + SNR</span></div><div class="cs-step-desc">Speech clips and audio quality</div><div class="cs-step-bar"></div></div>
          <div class="cs-step"><div class="cs-step-top"><span class="cs-step-num">05</span><span class="cs-step-name">Transcribe</span></div><div class="cs-step-desc">Two ASR systems</div><div class="cs-step-bar"></div></div>
          <div class="cs-step"><div class="cs-step-top"><span class="cs-step-num">06</span><span class="cs-step-name">Normalize + triage</span></div><div class="cs-step-desc">Normalize and flag disagreements</div><div class="cs-step-bar"></div></div>
        </div>""",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="cs-section-head"><h3>Configure a new recording</h3><span>Source settings and run options</span></div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.85, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="cs-panel-title"><span class="cs-icon">↗</span> Source recording</div><p class="cs-panel-sub">Choose a full recording to segment, or feed pre-segmented audio clips directly.</p>', unsafe_allow_html=True)
            input_mode = st.radio(
                "Input mode",
                ["Full recording (URL or file)", "Pre-segmented audio clips (skip segmentation)"],
                horizontal=True,
                key="pipeline_input_mode",
            )
            pre_segmented = input_mode == "Pre-segmented audio clips (skip segmentation)"

            segment_duration_unit = "Seconds"
            unit_label = "seconds"
            segment_min_duration = None
            segment_max_duration = None
            duration_input_error = False
            segment_min_duration_sec = None
            segment_max_duration_sec = None

            if not pre_segmented:
                st.markdown('<div class="cs-panel-title"><span class="cs-icon">⌁</span> Segment duration</div><p class="cs-panel-sub">Enter the minimum and maximum clip lengths for this run.</p>', unsafe_allow_html=True)
                segment_duration_unit = st.selectbox(
                    "Duration unit",
                    ["Minutes", "Seconds"],
                    key="segment_duration_unit_v4",
                )
                unit_label = segment_duration_unit.lower()
                duration_scale = 60.0 if segment_duration_unit == "Minutes" else 1.0
                duration_cols = st.columns(2)
                with duration_cols[0]:
                    segment_min_input = st.text_input(
                        f"Minimum segment length ({unit_label})",
                        key=f"segment_min_duration_{unit_label}_v4",
                        placeholder=f"Positive number in {unit_label}",
                        help="Required for each pipeline run. Decimal values are supported.",
                    )
                with duration_cols[1]:
                    segment_max_input = st.text_input(
                        f"Maximum segment length ({unit_label})",
                        key=f"segment_max_duration_{unit_label}_v4",
                        placeholder=f"Greater than the minimum, in {unit_label}",
                        help="Required for each pipeline run. Decimal values are supported.",
                    )
                try:
                    if segment_min_input.strip():
                        segment_min_duration = float(segment_min_input.strip())
                    if segment_max_input.strip():
                        segment_max_duration = float(segment_max_input.strip())
                except ValueError:
                    duration_input_error = True
                segment_min_duration_sec = (
                    segment_min_duration * duration_scale
                    if segment_min_duration is not None and segment_min_duration > 0
                    else None
                )
                segment_max_duration_sec = (
                    segment_max_duration * duration_scale
                    if segment_max_duration is not None and segment_max_duration > 0
                    else None
                )
                if segment_min_duration_sec is not None and segment_max_duration_sec is not None:
                    st.caption(
                        f"This run will use {segment_min_duration:g}–{segment_max_duration:g} "
                        f"{unit_label} ({segment_min_duration_sec:g}–{segment_max_duration_sec:g} seconds)."
                    )
                else:
                    st.caption("Enter both values. The range is required; no duration is assumed.")
                st.caption(
                    "Cuts prefer pauses and Whisper word boundaries. Short natural speech regions "
                    "can remain shorter, and a region with no safe cut can exceed the maximum."
                )
                if segment_max_duration_sec and segment_max_duration_sec > 30:
                    st.warning(
                        "Gemma 4 accepts audio clips up to 30 seconds. If Gemma is selected, "
                        "set the maximum segment length to 30 seconds or less."
                    )
                else:
                    st.caption(
                        "Gemma 4 accepts audio clips up to 30 seconds. Even with a lower "
                        "maximum, a segment may exceed it when no safe cut is found."
                    )
                st.divider()

            with st.form("pipeline_form", clear_on_submit=False):
                source = ""
                seg_uploads = None
                seg_paths_text = ""
                seg_dataset_name = ""
                if pre_segmented:
                    seg_dataset_name = st.text_input(
                        "Batch / recording name (optional)",
                        placeholder="e.g. podcast_ep04_clips",
                        help="Shown as the recording title in Review and Browse.",
                    )
                    seg_uploads = st.file_uploader(
                        "Upload pre-segmented audio clips",
                        type=["wav", "mp3", "m4a", "aac", "flac", "ogg", "opus", "wma", "webm"],
                        accept_multiple_files=True,
                        key="pipeline_segment_uploads",
                    )
                    seg_paths_text = st.text_area(
                        "Or enter local clip / folder paths (one per line)",
                        height=80,
                        placeholder="C:\\Data\\segments\\clip_001.wav\nC:\\Data\\segments\\",
                        help="All audio files in listed folders will be included without re-segmenting.",
                    )
                    st.caption("Stages 3–5 (classification and segmentation) will be skipped. Each clip is standardized to 16 kHz mono WAV and sent straight to SNR, ASR, normalization, and voting.")
                else:
                    source = st.text_input(
                        "Video URL or local media path",
                        placeholder="https://youtube.com/watch?v=…  or  C:\\Data\\recording.mp4",
                        help="Paste a supported video URL or the full path to a local audio/video file.",
                    )
                notes = st.text_area(
                    "Provenance, permissions and context",
                    placeholder="Licence / permission, speaker context, dialect, recording conditions…",
                    height=100,
                    help="These notes are saved with the recording metadata.",
                )
                st.divider()
                st.markdown('<div class="cs-panel-title"><span class="cs-icon">⚙</span> Transcription settings</div><p class="cs-panel-sub">Control language handling and how many segments are sent to the ASR systems.</p>', unsafe_allow_html=True)
                setting_cols = st.columns(2)
                with setting_cols[0]:
                    language_choice = st.selectbox(
                        "Speech language",
                        [
                            "Auto-detect Arabic/English",
                            "Arabic (including Arabic-English mix)",
                            "English",
                        ],
                        help=(
                            "Auto mode detects each segment with Whisper, then selects "
                            "Arabic or English for Cohere. Mixed Arabic-English speech "
                            "can use the Arabic option."
                        ),
                    )
                with setting_cols[1]:
                    choice = st.radio(
                        "Transcription scope",
                        ["Transcribe every segment", "Transcribe the first N segments"],
                        help="Limiting transcription is useful for a quick pipeline test.",
                    )
                run_gemma_asr = st.checkbox(
                    "Also run optional Gemma 4 audio transcription",
                    value=False,
                    help=(
                        "Requires llama.cpp with audio support and its llama-cli on PATH. "
                        "The first run downloads the Gemma 4 QAT GGUF model."
                    ),
                )
                gemini_ready, gemini_status = asr_transcriber.gemini_setup_status()
                run_gemini_asr = st.checkbox(
                    "Also run Gemini audio transcription (comparison)",
                    value=False,
                    disabled=not gemini_ready,
                    help=(
                        "Sends each selected segment's audio to Gemini and stores its "
                        "transcript separately. Configure GEMINI_API_KEY and install "
                        "requirements-cloud-asr.txt."
                    ),
                )
                st.caption(f"Gemini setup: {gemini_status}")
                jais_ready, jais_status = asr_transcriber.jais_asr_setup_status()
                run_jais_asr = st.checkbox(
                    "Also run local Jais-ASR comparison (Egyptian Arabic)",
                    value=False,
                    disabled=not jais_ready,
                    help=(
                        "Runs Jais-ASR locally through its compatible llama.cpp server. "
                        "The IFM-patched Jais-ASR server must be running on localhost."
                    ),
                )
                st.caption(f"Jais-ASR setup: {jais_status}")
                limit = None
                if choice == "Transcribe the first N segments":
                    limit = st.number_input(
                        "Maximum segments to transcribe",
                        min_value=1,
                        max_value=10000,
                        value=10,
                        step=1,
                        help="Only the first N exported segments are sent to the ASR systems.",
                    )
                transcription_language = {
                    "Auto-detect Arabic/English": "auto",
                    "Arabic (including Arabic-English mix)": "ar",
                    "English": "en",
                }[language_choice]
                st.divider()
                submitted = st.form_submit_button(
                    "▶  Run complete pipeline", type="primary", use_container_width=True
                )
            preview_source = Path(source.strip().strip('"')).expanduser() if source.strip() else None
            if (
                preview_source and preview_source.is_file()
                and segment_min_duration_sec and segment_max_duration_sec
                and segment_min_duration_sec < segment_max_duration_sec
            ):
                try:
                    preview_duration = float(sf.info(str(preview_source)).duration)
                    shortest_count = max(1, math.ceil(preview_duration / segment_max_duration_sec))
                    longest_count = max(1, math.ceil(preview_duration / segment_min_duration_sec))
                    st.caption(
                        f"Rough clip-count estimate: {shortest_count:,}–{longest_count:,} "
                        "if the entire file were speech. Actual counts depend on classified speech and safe boundaries."
                    )
                except (OSError, RuntimeError, ValueError):
                    pass

    with right:
        with st.container(border=True):
            st.markdown('<div class="cs-panel-title"><span class="cs-icon">◎</span> Run overview</div><p class="cs-panel-sub">What happens when you start processing.</p>', unsafe_allow_html=True)
            st.markdown('<div class="cs-info-panel"><div class="cs-info-kicker">Included in this run</div><div class="cs-info-title">End-to-end corpus preparation</div><div class="cs-info-copy">Ingestion · audio preparation · region classification · segmentation · WADA SNR · Whisper + Cohere ASR · optional Gemma, Gemini, and local Jais-ASR comparisons · normalization · triage</div></div>', unsafe_allow_html=True)
            st.markdown('<div class="cs-info-panel"><div class="cs-info-kicker">Language support</div><div class="cs-info-title">Arabic and English speech</div><div class="cs-info-copy">Automatic language handling or an explicit Arabic / English selection. Mixed Arabic-English speech can use the Arabic setting.</div></div>', unsafe_allow_html=True)
            st.markdown('<div class="cs-info-panel"><div class="cs-info-kicker">Quality and review</div><div class="cs-info-title">Human-in-the-loop workflow</div><div class="cs-info-copy">Model disagreements are retained for review. You can inspect segments, compare transcripts, make corrections and export the review CSV.</div></div>', unsafe_allow_html=True)
            st.caption("Tip: use a small transcription limit first to validate a new source before processing every segment.")

    if submitted:
        if not pre_segmented:
            if duration_input_error:
                st.error(f"Segment lengths must be valid numeric values in {unit_label}.")
                return
            if (
                segment_min_duration is not None
                and (not math.isfinite(segment_min_duration) or segment_min_duration <= 0)
            ) or (
                segment_max_duration is not None
                and (not math.isfinite(segment_max_duration) or segment_max_duration <= 0)
            ):
                st.error(f"Both segment lengths must be finite values greater than zero {unit_label}.")
                return
            if segment_min_duration_sec is None or segment_max_duration_sec is None:
                st.error(f"Enter both the minimum and maximum segment lengths in {unit_label}.")
                return
            if segment_max_duration_sec <= segment_min_duration_sec:
                st.error("Maximum segment length must be greater than the minimum.")
                return
            if not source.strip():
                st.error("Enter a video URL or local audio/video path before starting.")
                return
        else:
            local_seg_paths = [
                line.strip().strip('"').strip("'")
                for line in (seg_paths_text or "").splitlines()
                if line.strip()
            ]
            if not seg_uploads and not local_seg_paths:
                st.error("Upload at least one audio clip or enter a local clip/folder path.")
                return

        st.markdown('<div class="cs-section-head"><h3>Pipeline execution</h3><span>Live output from the processing pipeline</span></div>', unsafe_allow_html=True)
        with st.status("Running the corpus pipeline…", expanded=True) as status:
            progress_indicator = st.progress(0.0)
            progress_label = st.empty()
            run_started = time.monotonic()

            def show_pipeline_progress(message):
                status.write(message)
                stage_match = re.search(r"Stage\s+(\d+)(?:/(\d+))?", message, re.IGNORECASE)
                if stage_match:
                    stage_number = int(stage_match.group(1))
                    stage_total = int(stage_match.group(2) or 9)
                    fraction = stage_number / 9 if stage_total == 9 else 0.10
                    progress_indicator.progress(min(0.98, fraction))
                elapsed = int(time.monotonic() - run_started)
                progress_label.caption(f"{message} · Elapsed {elapsed // 60}m {elapsed % 60:02d}s")

            try:
                if pre_segmented:
                    with tempfile.TemporaryDirectory() as tmp:
                        upload_paths = []
                        for idx, up in enumerate(seg_uploads or []):
                            target_dir = Path(tmp) / f"{idx:05d}"
                            target_dir.mkdir(parents=True, exist_ok=True)
                            target = target_dir / Path(up.name).name
                            target.write_bytes(up.getvalue())
                            upload_paths.append(target)
                        result = run_segmented_pipeline(
                            segment_inputs=[*upload_paths, *local_seg_paths],
                            dataset_name=seg_dataset_name.strip() or None,
                            notes=notes.strip() or None,
                            run_snr=True,
                            run_transcription=True,
                            transcription_limit=int(limit) if limit is not None else None,
                            transcription_language=transcription_language,
                            run_gemma_asr=run_gemma_asr,
                            run_gemini_asr=run_gemini_asr,
                            run_jais_asr=run_jais_asr,
                            progress_callback=show_pipeline_progress,
                        )
                else:
                    result = run_pipeline(
                        url=source.strip(),
                        notes=notes.strip() or None,
                        max_segments=None,
                        run_snr=True,
                        run_transcription=True,
                        transcription_limit=int(limit) if limit is not None else None,
                        transcription_language=transcription_language,
                        run_gemma_asr=run_gemma_asr,
                        run_gemini_asr=run_gemini_asr,
                        run_jais_asr=run_jais_asr,
                        segment_min_duration_sec=float(segment_min_duration_sec),
                        segment_max_duration_sec=float(segment_max_duration_sec),
                        progress_callback=show_pipeline_progress,
                    )
                video_id = result["metadata"]["video_id"]
                title = result["metadata"].get("title") or video_id
                regions_count = len(result["regions"])
                segments_count = len(result["segments"])
                selected_count = (
                    min(segments_count, int(limit)) if limit is not None else segments_count
                )
                status.update(label="Pipeline completed successfully", state="complete")
                progress_indicator.progress(1.0)

                st.session_state["active_video"] = video_id
                st.session_state["last_pipeline_result"] = {
                    "video_id": video_id,
                    "title": title,
                    "regions": regions_count,
                    "segments": segments_count,
                    "selected": selected_count,
                    "segment_min": segment_min_duration_sec,
                    "segment_max": segment_max_duration_sec,
                    "segment_min_display": segment_min_duration,
                    "segment_max_display": segment_max_duration,
                    "segment_unit": unit_label,
                }

                st.markdown(
                    f'<div class="cs-result-banner"><strong>✓ Processing complete</strong><br><span style="color:#b8c8d1;font-size:.86rem">{html.escape(str(title))} · Recording ID: {html.escape(str(video_id))}</span></div>',
                    unsafe_allow_html=True,
                )
                if pre_segmented:
                    st.caption("Pre-segmented input: classification and segmentation were skipped.")
                else:
                    st.caption(
                        f"Preferred segment range: {segment_min_duration:g}–"
                        f"{segment_max_duration:g} {unit_label} ({segment_min_duration_sec:g}–"
                        f"{segment_max_duration_sec:g} seconds). Short natural speech regions may "
                        "be shorter; clips can exceed the maximum when no safe cut is found."
                    )
                metric_cols = st.columns(4)
                metric_cols[0].metric("Classified regions", f"{regions_count:,}")
                metric_cols[1].metric("Exported segments", f"{segments_count:,}")
                metric_cols[2].metric("Selected for ASR", f"{selected_count:,}")
                metric_cols[3].metric(
                    "Not sent to ASR", f"{max(0, segments_count - selected_count):,}"
                )

                with st.expander("Segmentation preview and boundary checks"):
                    segment_preview = pd.DataFrame([
                        {
                            "Segment": item.get("segment_id"),
                            "Duration (s)": item.get("duration_sec"),
                            "Boundary method": item.get("boundary_method"),
                            "Boundary status": item.get("boundary_check"),
                        }
                        for item in result.get("segments", [])
                    ])
                    if segment_preview.empty:
                        st.info("No segment boundaries were produced.")
                    else:
                        duration_summary = segment_preview["Duration (s)"].dropna()
                        summary_cols = st.columns(3)
                        summary_cols[0].metric("Median clip", f"{duration_summary.median():.1f}s")
                        summary_cols[1].metric("Shortest clip", f"{duration_summary.min():.1f}s")
                        summary_cols[2].metric("Longest clip", f"{duration_summary.max():.1f}s")
                        boundary_filter = st.selectbox(
                            "Boundary check", ["All", "Flagged for review", "Automatically checked"],
                            key=f"boundary_filter_{video_id}",
                        )
                        if boundary_filter == "Flagged for review":
                            segment_preview = segment_preview[
                                segment_preview["Boundary status"] == "flagged_manual_review"
                            ]
                        elif boundary_filter == "Automatically checked":
                            segment_preview = segment_preview[
                                segment_preview["Boundary status"] == "auto_verified"
                            ]
                        st.dataframe(segment_preview, hide_index=True, use_container_width=True)

                if segments_count:
                    csv_path = rs.ensure_csv(video_id, META)
                    result_cols = st.columns([1.4, 1])
                    with result_cols[0]:
                        st.markdown("**Your review dataset is ready**")
                        st.caption(f"CSV file: `{csv_path.name}`")
                    with result_cols[1]:
                        st.download_button(
                            "↓  Download review CSV",
                            data=_review_export_bytes(csv_path),
                            file_name=csv_path.name,
                            mime="text/csv",
                            key=f"pipeline_download_{video_id}",
                            use_container_width=True,
                        )
                    if st.button(
                        "Open review workspace  →",
                        type="primary",
                        key=f"open_review_{video_id}",
                    ):
                        st.session_state["workspace_page"] = "Review and export"
                        st.rerun()
                else:
                    st.warning(
                        "The source was processed, but no speech segments were exported. "
                        "Transcription and the review CSV were skipped. Check the "
                        "classified regions and speech-detection settings before rerunning."
                    )

                with st.expander("Technical run summary"):
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {"Pipeline output": "Classified regions", "Count": regions_count},
                                {"Pipeline output": "Exported segments", "Count": segments_count},
                                {"Pipeline output": "Segments selected for ASR", "Count": selected_count},
                            ]
                        ),
                        hide_index=True,
                        use_container_width=True,
                    )
            except Exception as exc:  # Preserve visible pipeline failure reporting.
                status.update(label="Pipeline stopped with an error", state="error")
                st.error("The pipeline could not complete. Review the error details below.")
                st.exception(exc)

    # Keep the latest successful run visible after Streamlit reruns.
    previous = st.session_state.get("last_pipeline_result")
    if previous and not submitted:
        st.markdown('<div class="cs-section-head"><h3>Latest completed run</h3><span>Most recent successful processing job</span></div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="cs-result-banner"><strong>✓ Last run available</strong><br><span style="color:#b8c8d1;font-size:.86rem">{html.escape(str(previous["title"]))} · {html.escape(str(previous["video_id"]))}</span></div>',
            unsafe_allow_html=True,
        )
        if "segment_min" in previous and "segment_max" in previous:
            display_min = previous.get("segment_min_display", previous["segment_min"])
            display_max = previous.get("segment_max_display", previous["segment_max"])
            display_unit = previous.get("segment_unit", "seconds")
            st.caption(f"Preferred segment range: {display_min:g}–{display_max:g} {display_unit}.")
        cols = st.columns(3)
        cols[0].metric("Classified regions", f"{previous['regions']:,}")
        cols[1].metric("Exported segments", f"{previous['segments']:,}")
        cols[2].metric("Selected for ASR", f"{previous['selected']:,}")


def _render_review():
    videos = _videos()
    st.title("Review transcripts and segments")
    st.caption(
        "Listen to the audio, compare model outputs, edit the final annotation, "
        "and save each decision to the per-video CSV."
    )
    if not videos:
        st.info("No transcript records yet. Run the pipeline first.")
        return

    with st.sidebar:
        st.subheader("Review settings")
        video_id = st.selectbox(
            "Recording", videos,
            index=videos.index(st.session_state["active_video"])
            if st.session_state.get("active_video") in videos else 0,
            key="review_video",
            on_change=_reset_review_position,
        )
        reviewer = st.text_input(
            "Your name (saved with changes)", key="reviewer_name"
        ).strip()
        review_route = st.radio(
            "Review route",
            ["Transcript issues", "Audio quality checks"],
            key="review_route",
            on_change=_reset_review_position,
            help="Each route has its own status and progress. A quality check does not accept or reopen a transcript.",
        )
        st.caption(
            "Transcript pending means the words need review. Quality pending means "
            "the audio or model-quality warning needs a separate check."
        )
        if review_route == "Transcript issues":
            shown_vote_status = st.multiselect(
                "Transcript vote statuses", VOTE_STATUSES,
                default=["needs_review", "insufficient_models"],
                key="review_vote_status",
                on_change=_reset_review_position,
            )
            show_status = st.radio(
                "Transcript queue", ["Pending only", "All segments"],
                key="transcript_review_queue_status",
                on_change=_reset_review_position,
            )
        else:
            shown_vote_status = None
            show_status = st.radio(
                "Quality-check queue", ["Pending checks", "All flagged segments"],
                key="quality_check_queue_status",
                on_change=_reset_review_position,
            )
        order = st.selectbox(
            "Order", ["Hardest first", "Recording order", "Random spot-check"],
            key="review_order",
        )
        review_search = st.text_input(
            "Find a segment or transcript", key="review_search",
            on_change=_reset_review_position,
            placeholder="Segment ID or text",
        ).strip().casefold()

    try:
        clips = rs.load_clips(video_id, META, PROJECT_ROOT)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not load this recording: {exc}")
        return

    decisions = rs.latest_decisions(clips)
    counts = rs.progress(clips, decisions)
    order_key = {
        "Hardest first": "priority",
        "Recording order": "recording",
        "Random spot-check": "random",
    }[order]
    if review_route == "Audio quality checks":
        # Quality checks include accepted and pending transcripts, but are
        # filtered only by the independent quality-check status.
        queue = rs.build_queue(
            clips, decisions, labels=None, statuses=None, order=order_key, seed=1,
        )
        queue = [item for item in queue if item.get("quality_flags")]
        if show_status == "Pending checks":
            queue = [item for item in queue if item.get("quality_check_status") == "pending"]
    else:
        queue = rs.build_queue(
            clips,
            decisions,
            labels=shown_vote_status or None,
            statuses=("pending",) if show_status == "Pending only" else None,
            order=order_key,
            seed=1,
        )
    reason_values = {
        reason for item in clips
        for reason in (
            list(item.get("quality_flags") or [])
            if review_route == "Audio quality checks"
            else _vote_reasons(item) + list(item.get("normalization_flags") or [])
        )
    }
    selected_reasons = st.multiselect(
        "Filter by review reason",
        sorted(reason_values),
        key=f"review_reasons_{video_id}",
        on_change=_reset_review_position,
        placeholder="Show all reasons",
    )
    if selected_reasons:
        selected_reason_set = set(selected_reasons)
        queue = [
            item for item in queue
            if selected_reason_set.intersection(
                list(item.get("quality_flags") or [])
                if review_route == "Audio quality checks"
                else _vote_reasons(item) + list(item.get("normalization_flags") or [])
            )
        ]
    if review_search:
        queue = [
            item for item in queue
            if review_search in " ".join(str(item.get(field) or "") for field in (
                "segment_id", "final_transcript", "asr_a_text", "asr_b_text",
                "asr_c_text", "asr_d_text", "asr_e_text", "asr_f_text"
            )).casefold()
        ]

    if review_route == "Transcript issues":
        reviewed = counts["total"] - counts["pending"]
        st.caption("Transcript review progress")
        st.progress(reviewed / counts["total"] if counts["total"] else 0.0)
        progress_cols = st.columns(5)
        progress_cols[0].metric("Reviewed transcripts", f"{reviewed}/{counts['total']}")
        progress_cols[1].metric("Accepted", counts["accepted"])
        progress_cols[2].metric("Corrected", counts["corrected"])
        progress_cols[3].metric("Rejected", counts["rejected"])
        progress_cols[4].metric("Pending transcript", counts["pending"])
    else:
        quality_items = [
            item for item in clips
            if item.get("quality_flags")
            and rs.status_of(decisions.get(item["segment_id"])) != "deleted"
        ]
        quality_checked = sum(
            item.get("quality_check_status") == "checked" for item in quality_items
        )
        quality_pending = max(0, len(quality_items) - quality_checked)
        st.caption("Audio-quality check progress · independent of transcript decisions")
        st.progress(quality_checked / len(quality_items) if quality_items else 0.0)
        progress_cols = st.columns(3)
        progress_cols[0].metric("Flagged for quality", len(quality_items))
        progress_cols[1].metric("Quality checks complete", quality_checked)
        progress_cols[2].metric("Pending quality checks", quality_pending)
    notice = st.session_state.pop("review_notice", None)
    if notice:
        st.success(notice)

    output_csv = rs.csv_path(video_id, META)
    if output_csv.exists():
        st.download_button(
            "Download per-video CSV",
            data=_review_export_bytes(output_csv),
            file_name=output_csv.name,
            mime="text/csv",
            key=f"download_{video_id}",
        )

    if not queue:
        st.success("No segments match these filters.")
        return

    pos = min(max(st.session_state.get("review_pos", 0), 0), len(queue) - 1)
    st.session_state["review_pos"] = pos
    clip = queue[pos]
    sid = clip["segment_id"]
    st.subheader(f"Segment {pos + 1} of {len(queue)} · {sid}")

    start_key, end_key = f"start_{sid}", f"end_{sid}"
    label_key, quality_key, text_key = f"label_{sid}", f"quality_{sid}", f"final_{sid}"
    if start_key not in st.session_state:
        st.session_state[start_key] = float(clip.get("start_sec") or 0.0)
    if end_key not in st.session_state:
        st.session_state[end_key] = float(clip.get("end_sec") or 0.0)
    if label_key not in st.session_state:
        prior_label = clip.get("label") or clip.get("region_label") or "speech"
        st.session_state[label_key] = prior_label if prior_label in LABELS else "speech"
    if quality_key not in st.session_state:
        prior_quality = clip.get("quality") or ""
        st.session_state[quality_key] = prior_quality if prior_quality in QUALITIES else ""
    if text_key not in st.session_state:
        decision = decisions.get(sid)
        st.session_state[text_key] = rs.starting_text(clip, decision)

    vote_slots = clip.get("vote_word_slots") or []
    consensus_slot_times = _consensus_slot_times(
        clip.get("whisper_word_timestamps"),
        vote_slots,
        sid,
        clip_start_sec=st.session_state[start_key],
    )
    audio_source = _source_wav(video_id)
    if audio_source:
        source_duration = float(sf.info(str(audio_source)).duration)
        # Segment end_sec can be rounded slightly above the exact WAV duration (e.g. 316.459 vs 316.4586875).
        st.session_state[start_key] = min(max(float(st.session_state[start_key]), 0.0), source_duration)
        st.session_state[end_key] = min(max(float(st.session_state[end_key]), 0.0), source_duration)
        bounds = st.columns(2)
        with bounds[0]:
            st.number_input("Start (seconds)", min_value=0.0, max_value=source_duration, step=0.05, key=start_key, disabled=review_route != "Transcript issues")
        with bounds[1]:
            st.number_input("End (seconds)", min_value=0.0, max_value=source_duration, step=0.05, key=end_key, disabled=review_route != "Transcript issues")
        if st.session_state[end_key] > st.session_state[start_key]:
            payload = _audio_bytes(audio_source, st.session_state[start_key], st.session_state[end_key])
            if payload:
                _audio_player(
                    payload,
                    1.0,
                    consensus_slot_times=(
                        consensus_slot_times if review_route == "Transcript issues" else None
                    ),
                )
            context_start = max(0.0, st.session_state[start_key] - 2.0)
            context_end = st.session_state[end_key] + 2.0
            context = _audio_bytes(audio_source, context_start, context_end)
            if context:
                with st.expander("Listen around the segment cuts (2 seconds of context)"):
                    _audio_player(context, 1.0)
    else:
        audio_path = Path(clip["audio_abspath"]) if clip.get("audio_abspath") else None
        if audio_path and audio_path.is_file():
            _audio_player(
                audio_path.read_bytes(),
                1.0,
                consensus_slot_times=(
                    consensus_slot_times if review_route == "Transcript issues" else None
                ),
            )
        else:
            st.warning("Audio file is unavailable for this segment.")

    with st.expander("Add, split, merge, or delete segments"):
        st.caption(
            "Structural edits and their audit history are stored in the review CSV. "
            "WADA SNR is recalculated when source audio is available; new or "
            "changed segments need fresh ASR transcripts. Make these edits in Transcript issues."
        )
        if not reviewer:
            st.info("Enter your name in Review settings to enable structural edits.")
        split_key = f"split_point_{sid}"
        if split_key not in st.session_state:
            st.session_state[split_key] = (
                st.session_state[start_key] + st.session_state[end_key]
            ) / 2
        st.number_input(
            "Split this segment at (seconds)",
            min_value=0.0,
            step=0.05,
            key=split_key,
            disabled=not reviewer or review_route != "Transcript issues",
        )
        split_col, delete_col = st.columns(2)
        if split_col.button("Split segment", key=f"split_{sid}", disabled=not reviewer or review_route != "Transcript issues"):
            try:
                split_at = st.session_state[split_key]
                child_snrs = (
                    [_wada_snr(audio_source, st.session_state[start_key], split_at),
                     _wada_snr(audio_source, split_at, st.session_state[end_key])]
                    if audio_source else [None, None]
                )
                child_ids = rs.split_segment(video_id, sid, split_at, reviewer, META, snrs=child_snrs)
                for child_id, (child_start, child_end), child_snr in zip(
                    child_ids,
                    [(st.session_state[start_key], split_at), (split_at, st.session_state[end_key])],
                    child_snrs,
                ):
                    if audio_source:
                        audio_file = _save_reviewed_audio(video_id, child_id, audio_source, child_start, child_end)
                        rs.update_review(
                            video_id, child_id, "pending", changed_by=reviewer,
                            start=child_start, end=child_end, snr=child_snr,
                            audio_file=audio_file, metadata_dir=META,
                        )
                st.session_state["review_notice"] = "Segment split. The original row remains marked deleted for audit."
                st.rerun()
            except (ValueError, KeyError, OSError) as exc:
                st.error(str(exc))
        if delete_col.button("Delete segment", key=f"delete_{sid}", disabled=not reviewer or review_route != "Transcript issues"):
            try:
                rs.delete_segment(video_id, sid, reviewer, META)
                st.session_state["review_notice"] = "Segment marked deleted; its row and change history remain in the CSV."
                st.rerun()
            except (ValueError, KeyError, OSError) as exc:
                st.error(str(exc))

        active_ids = [
            c["segment_id"] for c in clips
            if rs.status_of(decisions.get(c["segment_id"])) != "deleted"
        ]
        merge_choices = [candidate for candidate in active_ids if candidate != sid]
        if merge_choices:
            selected_merge = st.multiselect(
                "Choose one other segment to merge with this one",
                merge_choices,
                max_selections=1,
                key=f"merge_with_{sid}",
                disabled=not reviewer or review_route != "Transcript issues",
            )
            if st.button(
                "Merge selected segments",
                key=f"merge_{sid}",
                disabled=not reviewer or review_route != "Transcript issues" or not selected_merge,
            ):
                try:
                    other = next(c for c in clips if c["segment_id"] == selected_merge[0])
                    merge_start = min(float(clip["start_sec"] or 0), float(other["start_sec"] or 0))
                    merge_end = max(float(clip["end_sec"] or 0), float(other["end_sec"] or 0))
                    merged_snr = _wada_snr(audio_source, merge_start, merge_end) if audio_source else None
                    merged_id = rs.merge_segments(video_id, [sid, selected_merge[0]], reviewer, META, snr=merged_snr)
                    if audio_source:
                        merged_audio = _save_reviewed_audio(video_id, merged_id, audio_source, merge_start, merge_end)
                        rs.update_review(
                            video_id, merged_id, "pending", changed_by=reviewer,
                            start=merge_start, end=merge_end, snr=merged_snr,
                            audio_file=merged_audio, metadata_dir=META,
                        )
                    st.session_state["review_notice"] = "Segments merged. Source rows remain marked deleted for audit."
                    st.rerun()
                except (ValueError, KeyError, OSError) as exc:
                    st.error(str(exc))

        st.markdown("**Add a segment from the source audio**")
        add_cols = st.columns(2)
        add_start = add_cols[0].number_input(
            "New segment start (seconds)", min_value=0.0,
            max_value=float(source_duration) if audio_source else None, value=0.0,
            step=0.05, key=f"add_start_{video_id}", disabled=not reviewer or review_route != "Transcript issues",
        )
        add_end = add_cols[1].number_input(
            "New segment end (seconds)", min_value=0.0,
            max_value=float(source_duration) if audio_source else None, value=1.0,
            step=0.05, key=f"add_end_{video_id}", disabled=not reviewer or review_route != "Transcript issues",
        )
        add_label = st.selectbox(
            "New segment label", LABELS,
            key=f"add_label_{video_id}", disabled=not reviewer or review_route != "Transcript issues",
        )
        if st.button("Add segment", key=f"add_segment_{video_id}", disabled=not reviewer or review_route != "Transcript issues"):
            try:
                new_id = rs.add_segment(
                    video_id, add_start, add_end, reviewer,
                    label=add_label,
                    snr=_wada_snr(audio_source, add_start, add_end) if audio_source else None,
                    metadata_dir=META,
                )
                if audio_source:
                    new_audio = _save_reviewed_audio(video_id, new_id, audio_source, add_start, add_end)
                    rs.update_review(
                        video_id, new_id, "pending", changed_by=reviewer,
                        start=add_start, end=add_end,
                        snr=_wada_snr(audio_source, add_start, add_end),
                        audio_file=new_audio, metadata_dir=META,
                    )
                st.session_state["review_notice"] = f"Added {new_id}; it is pending transcript and SNR review."
                st.rerun()
            except (ValueError, KeyError, OSError) as exc:
                st.error(str(exc))

    vote_status = clip.get("vote_status") or "insufficient_models"
    info, transcripts = st.columns([1, 2])
    with info:
        st.markdown(f"**Transcript vote:** {vote_status}")
        st.caption(
            f"Model outputs counted: {clip.get('vote_model_count', 0)} · "
            f"Unresolved word slots: {clip.get('vote_unresolved_words', 0)}"
        )
        quality_flags = clip.get("quality_flags") or []
        st.markdown(
            "**Audio / model quality:** "
            + ("warning" if quality_flags else "no warning")
        )
        st.markdown(f"**Transcript review status:** {rs.status_of(decisions.get(sid))}")
        st.markdown(
            "**Quality check status:** "
            + str(clip.get("quality_check_status") or "not_required")
        )
        if clip.get("quality_checked_by"):
            st.caption(f"Quality checked by {clip['quality_checked_by']}")
        if clip.get("wer") is not None:
            st.caption(f"Whisper–Cohere diagnostic · WER {clip['wer']:.3f} · CER {clip.get('cer', 0):.3f}")
        if clip.get("snr_wada_db") is not None:
            st.caption(f"WADA SNR: {clip['snr_wada_db']:.2f} dB")
        boundary_method = clip.get("boundary_method") or "unknown"
        boundary_name = {
            "energy_pause_v2": "detected pause",
            "whisper_word_timestamps_v1": "Whisper word timestamp",
        }.get(boundary_method, boundary_method.replace("_", " "))
        st.caption(
            f"Boundary: {boundary_name} · "
            f"{clip.get('boundary_check') or 'not recorded'}"
        )
        st.markdown(
            "**Vote reasons**<br>" + _reason_badges(clip.get("vote_reasons")),
            unsafe_allow_html=True,
        )
        st.markdown(
            "**Quality flags**<br>" + _reason_badges(quality_flags),
            unsafe_allow_html=True,
        )
        if review_route == "Transcript issues":
            st.markdown(
                "**Transcript normalization notes**<br>"
                + _reason_badges(clip.get("normalization_flags")),
                unsafe_allow_html=True,
            )
    with transcripts:
        _render_vote_and_final_transcript(
            vote_slots,
            sid,
            text_key,
            review_route == "Transcript issues",
            review_route,
            vote_status,
            has_timing_matches=bool(consensus_slot_times),
        )
        st.caption(
            "A word enters the transcript only with a strict majority of models "
            "that produced a transcript for this segment (for example, 2 of 3). "
            "This vote preview uses normalized spelling; the final draft keeps the "
            "majority raw spelling when available. "
            "Highlighted words are unresolved; click one to select a model's word "
            "or type a correction. Majority omissions appear as 〔omitted〕."
        )
        with st.expander(f"Word-by-word model votes ({len(vote_slots)} slots)"):
            vote_rows = _vote_table_rows(vote_slots)
            if vote_rows:
                st.dataframe(pd.DataFrame(vote_rows), use_container_width=True, hide_index=True)
            else:
                st.info("No model outputs are available for voting yet.")
        language_a = clip.get("asr_a_language") or "unknown"
        language_b = clip.get("asr_b_language") or "unknown"
        direction_a = "rtl" if language_a == "ar" else "ltr"
        direction_b = "rtl" if language_b == "ar" else "ltr"
        alignment_a = "right" if language_a == "ar" else "left"
        alignment_b = "right" if language_b == "ar" else "left"
        st.markdown(f"**Model A · faster-whisper · {html.escape(language_a)}**")
        st.markdown(
            f"<div style='direction:{direction_a};text-align:{alignment_a};font-size:1.2rem;line-height:1.8;padding:.55rem .7rem;border:1px solid rgba(128,128,128,.35);border-radius:8px;white-space:pre-wrap'>{html.escape(rs.clean_text(clip.get('asr_a_text')) or '—')}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(f"**Model B · {html.escape(clip.get('asr_b_engine') or 'Cohere')} · {html.escape(language_b)}**")
        st.markdown(
            f"<div style='direction:{direction_b};text-align:{alignment_b};font-size:1.2rem;line-height:1.8;padding:.55rem .7rem;border:1px solid rgba(128,128,128,.35);border-radius:8px;white-space:pre-wrap'>{html.escape(rs.clean_text(clip.get('asr_b_text')) or '—')}</div>",
            unsafe_allow_html=True,
        )
        st.markdown("**Model C · Gemma 4 audio ASR**")
        st.markdown(
            f"<div style='direction:rtl;text-align:right;font-size:1.2rem;line-height:1.8;padding:.55rem .7rem;border:1px solid rgba(128,128,128,.35);border-radius:8px;white-space:pre-wrap'>{html.escape(rs.clean_text(clip.get('asr_c_text')) or '—')}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"**Model D · {html.escape(clip.get('asr_d_engine') or 'Gemini')} · "
            f"{html.escape(clip.get('asr_d_language') or 'ar')}**"
        )
        st.markdown(
            f"<div style='direction:rtl;text-align:right;font-size:1.2rem;line-height:1.8;padding:.55rem .7rem;border:1px solid rgba(128,128,128,.35);border-radius:8px;white-space:pre-wrap'>{html.escape(rs.clean_text(clip.get('asr_d_text')) or '—')}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"**Model F · {html.escape(clip.get('asr_f_engine') or 'Jais-ASR')} · "
            f"{html.escape(clip.get('asr_f_language') or 'EG')}**"
        )
        st.markdown(
            f"<div style='direction:rtl;text-align:right;font-size:1.2rem;line-height:1.8;padding:.55rem .7rem;border:1px solid rgba(128,128,128,.35);border-radius:8px;white-space:pre-wrap'>{html.escape(rs.clean_text(clip.get('asr_f_text')) or '—')}</div>",
            unsafe_allow_html=True,
        )
        asr_audio = Path(clip["audio_abspath"]) if clip.get("audio_abspath") else None
        if st.button(
            "Transcribe this segment with both models",
            key=f"transcribe_review_{sid}",
            disabled=review_route != "Transcript issues" or not reviewer or not (asr_audio and asr_audio.is_file()),
            help="Runs faster-whisper, then Cohere, and saves each result to the review CSV.",
        ):
            from src import transcriber

            saved_a = False
            try:
                with st.spinner("Running Model A (faster-whisper)…"):
                    model_a = transcriber.load_whisper()
                    try:
                        result_a = transcriber.transcribe_whisper(
                            model_a, asr_audio, language="auto"
                        )
                    finally:
                        del model_a
                        transcriber.unload_model()
                    rs.save_asr_results(
                        video_id, sid, result_a, reviewer, metadata_dir=META
                    )
                    saved_a = True
                    if not st.session_state.get(text_key):
                        st.session_state[text_key] = result_a.get("asr_a_text", "")

                detected_language = str(
                    result_a.get("asr_a_language") or ""
                ).lower().split("-")[0]
                if detected_language not in transcriber.SUPPORTED_COHERE_LANGUAGES:
                    st.session_state["review_notice"] = (
                        f"Model A transcript saved. Model B was skipped because "
                        f"Whisper detected unsupported language "
                        f"'{detected_language or 'unknown'}'."
                    )
                    st.rerun()

                with st.spinner("Running Model B (Cohere)…"):
                    processor_b, model_b = transcriber.load_cohere()
                    try:
                        result_b = transcriber.transcribe_cohere(
                            processor_b,
                            model_b,
                            asr_audio,
                            language=detected_language,
                            language_mode="auto",
                        )
                    finally:
                        del model_b, processor_b
                        transcriber.unload_model()
                    rs.save_asr_results(
                        video_id, sid, result_b, reviewer, metadata_dir=META
                    )

                st.session_state["review_notice"] = (
                    f"Both model transcripts saved for {sid}."
                )
                st.rerun()
            except Exception as exc:
                if saved_a:
                    st.session_state["review_notice"] = (
                        f"Model A transcript saved for {sid}; Model B failed: {exc}"
                    )
                    st.rerun()
                st.error(f"Could not transcribe {sid}: {exc}")

        if st.button(
            "Transcribe this segment with Gemma 4",
            key=f"transcribe_gemma_{sid}",
            disabled=review_route != "Transcript issues" or not reviewer or not (asr_audio and asr_audio.is_file()),
            help="Runs Gemma 4's audio model through llama.cpp; Ollama's Gemma endpoint does not accept audio.",
        ):
            from src import transcriber
            try:
                with st.spinner("Running Gemma 4 audio transcription…"):
                    result_c = transcriber.transcribe_gemma4(asr_audio, language="auto")
                rs.save_asr_results(video_id, sid, result_c, reviewer, metadata_dir=META)
                st.session_state["review_notice"] = f"Gemma 4 transcript saved for {sid}."
                st.rerun()
            except Exception as exc:
                st.error(f"Could not transcribe {sid} with Gemma 4: {exc}")

        gemini_ready, gemini_status = asr_transcriber.gemini_setup_status()
        if st.button(
            "Transcribe this segment with Gemini",
            key=f"transcribe_gemini_{sid}",
            disabled=review_route != "Transcript issues" or not reviewer or not gemini_ready or not (asr_audio and asr_audio.is_file()),
            help=f"{gemini_status} Sends this segment's audio to Gemini.",
        ):
            try:
                with st.spinner("Transcribing this segment with Gemini…"):
                    result_d = asr_transcriber.transcribe_gemini_api(asr_audio)
                rs.save_asr_results(video_id, sid, result_d, reviewer, metadata_dir=META)
                st.session_state["review_notice"] = f"Gemini transcript saved for {sid}."
                st.rerun()
            except Exception as exc:
                st.error(f"Could not transcribe {sid} with Gemini: {exc}")

        jais_ready, jais_status = asr_transcriber.jais_asr_setup_status()
        if st.button(
            "Transcribe this segment with Jais-ASR",
            key=f"transcribe_jais_{sid}",
            disabled=review_route != "Transcript issues" or not reviewer or not jais_ready or not (asr_audio and asr_audio.is_file()),
            help=f"{jais_status} Runs locally; audio is sent to your local Jais-ASR server.",
        ):
            try:
                with st.spinner("Transcribing this segment with Jais-ASR…"):
                    result_f = asr_transcriber.transcribe_jais_asr_api(asr_audio)
                rs.save_asr_results(video_id, sid, result_f, reviewer, metadata_dir=META)
                st.session_state["review_notice"] = f"Jais-ASR transcript saved for {sid}."
                st.rerun()
            except Exception as exc:
                st.error(f"Could not transcribe {sid} with Jais-ASR: {exc}")

    picks = st.columns(5)
    if picks[0].button("Use Model A", key=f"use_a_{sid}", disabled=review_route != "Transcript issues", use_container_width=True):
        st.session_state[text_key] = clip.get("asr_a_text") or ""
        st.rerun()
    if picks[1].button("Use Model B", key=f"use_b_{sid}", disabled=review_route != "Transcript issues" or not clip.get("asr_b_text"), use_container_width=True):
        st.session_state[text_key] = clip.get("asr_b_text") or ""
        st.rerun()
    if picks[2].button("Use Gemma 4", key=f"use_c_{sid}", disabled=review_route != "Transcript issues" or not clip.get("asr_c_text"), use_container_width=True):
        st.session_state[text_key] = clip.get("asr_c_text") or ""
        st.rerun()
    if picks[3].button("Use Gemini", key=f"use_d_{sid}", disabled=review_route != "Transcript issues" or not clip.get("asr_d_text"), use_container_width=True):
        st.session_state[text_key] = clip.get("asr_d_text") or ""
        st.rerun()
    if picks[4].button("Use Jais-ASR", key=f"use_f_{sid}", disabled=review_route != "Transcript issues" or not clip.get("asr_f_text"), use_container_width=True):
        st.session_state[text_key] = clip.get("asr_f_text") or ""
        st.rerun()

    st.markdown(
        "#### Human annotation"
        if review_route == "Transcript issues"
        else "#### Audio-quality check"
    )
    edit_cols = st.columns(2)
    with edit_cols[0]:
        st.selectbox(
            "Segment label", LABELS, key=label_key,
            disabled=review_route != "Transcript issues",
        )
    with edit_cols[1]:
        st.selectbox("Audio quality", QUALITIES, key=quality_key,
                     format_func=lambda value: value or "Choose clean/noisy",
                     disabled=review_route != "Audio quality checks")
        st.caption("Initial quality is clean at WADA SNR ≥20 dB; change it when listening shows otherwise.")
    if clip.get("gemma_msa_text"):
        st.markdown(f"**Saved MSA suggestion:** {html.escape(clip['gemma_msa_text'])}")

    save = reject = reopen = quality_save = quality_reopen = False
    if review_route == "Audio quality checks":
        action_cols = st.columns([2, 2, 1, 1])
        quality_save = action_cols[0].button(
            "Mark quality checked & next", type="primary",
            key=f"quality_check_{sid}", disabled=not reviewer,
            use_container_width=True,
        )
        quality_reopen = action_cols[1].button(
            "Reopen quality check", key=f"quality_reopen_{sid}",
            disabled=(not reviewer or clip.get("quality_check_status") != "checked"),
            use_container_width=True,
        )
        back = action_cols[2].button(
            "Previous", key=f"back_quality_{sid}", disabled=pos == 0,
            use_container_width=True,
        )
        skip = action_cols[3].button(
            "Next", key=f"skip_quality_{sid}", disabled=pos >= len(queue) - 1,
            use_container_width=True,
        )
        st.caption("Quality-check actions update only quality status and reviewer attribution.")
    else:
        action_cols = st.columns([2, 1, 1, 1, 1])
        save = action_cols[0].button(
            "Save & next pending", type="primary", key=f"save_{sid}",
            use_container_width=True, shortcut="Alt+S",
        )
        reject = action_cols[1].button(
            "Mark difficult", key=f"reject_{sid}", use_container_width=True,
            shortcut="Alt+D",
        )
        back = action_cols[2].button(
            "Previous", key=f"back_{sid}", disabled=pos == 0,
            use_container_width=True, shortcut="K",
        )
        skip = action_cols[3].button(
            "Next", key=f"skip_{sid}", disabled=pos >= len(queue) - 1,
            use_container_width=True, shortcut="J",
        )
        reopen = action_cols[4].button(
            "Reopen", key=f"reopen_{sid}",
            disabled=rs.status_of(decisions.get(sid)) == "pending",
            use_container_width=True,
        )
        st.caption("Shortcuts: J next · K previous · Alt+S save and continue · Alt+D mark difficult. Shortcuts pause while you type in an input.")

    if back:
        st.session_state["review_pos"] = max(0, pos - 1)
        st.rerun()
    if skip:
        st.session_state["review_pos"] = min(len(queue) - 1, pos + 1)
        st.rerun()
    if quality_save or quality_reopen:
        if not reviewer:
            st.error("Enter your name in Review settings before saving a quality check.")
        else:
            new_quality_status = "pending" if quality_reopen else "checked"
            try:
                rs.save_quality_check(
                    video_id,
                    sid,
                    new_quality_status,
                    st.session_state[quality_key],
                    reviewer,
                    metadata_dir=META,
                )
                quality_queue_is_pending = show_status == "Pending checks"
                if quality_queue_is_pending and quality_save:
                    st.session_state["review_pos"] = max(0, min(pos, len(queue) - 1))
                else:
                    st.session_state["review_pos"] = max(0, min(pos + 1, len(queue) - 1))
                st.session_state["review_notice"] = (
                    f"Quality check {new_quality_status} for {sid}. Transcript review status was unchanged."
                )
                st.rerun()
            except (ValueError, KeyError, OSError) as exc:
                st.error(str(exc))
    elif save or reject or reopen:
        if not reviewer:
            st.error("Enter your name in Review settings before saving changes.")
        else:
            final_text = "" if reject else st.session_state[text_key]
            if not reject and not rs.clean_text(final_text):
                st.error("Final transcript cannot be empty. Use Mark difficult if it is unrecoverable.")
            elif (
                not reject
                and not reopen
                and clip.get("vote_status") != "accepted"
                and rs.clean_text(final_text) == rs.clean_text(clip.get("vote_text"))
                and clip.get("vote_unresolved_words", 0)
            ):
                st.error(
                    "The vote draft omits unresolved word slots. Add the missing words "
                    "or choose a complete model transcript before saving."
                )
            elif st.session_state[end_key] <= st.session_state[start_key]:
                st.error("Segment end must be later than its start.")
            else:
                if reopen:
                    status = "pending"
                elif reject:
                    status = "rejected"
                elif rs.clean_text(final_text) in {
                    rs.clean_text(clip.get("vote_text")),
                    rs.clean_text(clip.get("asr_a_text")),
                    rs.clean_text(clip.get("asr_b_text")),
                    rs.clean_text(clip.get("asr_c_text")),
                    rs.clean_text(clip.get("asr_d_text")),
                    rs.clean_text(clip.get("asr_e_text")),
                    rs.clean_text(clip.get("asr_f_text")),
                }:
                    status = "accepted"
                else:
                    status = "corrected"
                try:
                    bounds_changed = (
                        abs(st.session_state[start_key] - float(clip.get("start_sec") or 0.0)) > 0.001
                        or abs(st.session_state[end_key] - float(clip.get("end_sec") or 0.0)) > 0.001
                    )
                    audio_file = clip.get("audio_path") or ""
                    if audio_source and bounds_changed:
                        audio_file = _save_reviewed_audio(
                            video_id, sid, audio_source,
                            st.session_state[start_key], st.session_state[end_key],
                        )
                    rs.update_review(
                        video_id=video_id,
                        segment_id=sid,
                        status=status,
                        final_transcript=final_text,
                        label=st.session_state[label_key],
                        quality=st.session_state[quality_key],
                        changed_by=reviewer,
                        start=st.session_state[start_key],
                        end=st.session_state[end_key],
                        snr=(
                            _wada_snr(audio_source, st.session_state[start_key], st.session_state[end_key])
                            if audio_source else None
                        ),
                        audio_file=audio_file,
                        metadata_dir=META,
                    )
                    if not (show_status == "All segments" and reopen):
                        if show_status == "Pending only":
                            # The saved row drops out of this queue, so its index now
                            # points directly at the next pending segment.
                            st.session_state["review_pos"] = min(pos, len(queue) - 1)
                        else:
                            st.session_state["review_pos"] = min(pos + 1, len(queue) - 1)
                    st.session_state["review_notice"] = f"Saved {status} for {sid}; change history is in the CSV."
                    st.rerun()
                except (ValueError, KeyError, OSError) as exc:
                    st.error(str(exc))


def _step_browse_segment(state_key, segment_ids, step):
    current = st.session_state.get(state_key)
    try:
        index = segment_ids.index(current)
    except ValueError:
        index = 0
    index = min(max(index + step, 0), len(segment_ids) - 1)
    st.session_state[state_key] = segment_ids[index]


def _gemma_transcript_sources(clip):
    sources = {}
    source_fields = [
        ("Saved final transcript", "final_transcript"),
        ("Word-vote draft", "vote_text"),
        ("Model A", "asr_a_text"),
        ("Model B", "asr_b_text"),
        ("Gemma ASR", "asr_c_text"),
        ("Gemini ASR", "asr_d_text"),
        ("Model E", "asr_e_text"),
        ("Jais-ASR", "asr_f_text"),
    ]
    for label, field in source_fields:
        text = rs.clean_text(clip.get(field))
        if text:
            sources[label] = text
    return sources


def _gemma_best_transcript(clip, sources):
    final_text = sources.get("Saved final transcript")
    if final_text and clip.get("human_reviewed_by"):
        return "Saved final transcript", final_text
    if "Word-vote draft" in sources:
        return "Word-vote draft", sources["Word-vote draft"]
    for label in ("Model A", "Model B", "Gemma ASR", "Gemini ASR", "Model E", "Jais-ASR"):
        if label in sources:
            return label, sources[label]
    if final_text:
        return "Saved final transcript", final_text
    return "", ""


def _gemma_segment_text_controls(
    *,
    video_id: str,
    clip_by_id: dict,
    display_segment,
    prefix: str,
    title: str,
    subtitle: str,
    text_label: str,
    text_placeholder: str,
):
    """Render shared segment/source/text controls for single-segment Gemma tools."""
    st.subheader(title)
    st.caption(subtitle)
    segment_id = st.selectbox(
        "Segment", list(clip_by_id), key=f"gemma_{prefix}_segment_{video_id}",
        format_func=display_segment,
    )
    clip = clip_by_id[segment_id]
    sources = _gemma_transcript_sources(clip)
    source_options = ["Best available transcript", *sources]
    source = st.selectbox(
        "Transcript source", source_options,
        key=f"gemma_{prefix}_source_{video_id}_{segment_id}",
        help="Best available prefers a human-saved final transcript, then the word vote, then the first available model transcript.",
    )
    if source == "Best available transcript":
        resolved_source, default_text = _gemma_best_transcript(clip, sources)
    else:
        resolved_source, default_text = source, sources[source]
    text_input = st.text_area(
        f"{text_label} · {resolved_source or 'no transcript available'}",
        value=default_text,
        height=150,
        key=f"gemma_{prefix}_input_{video_id}_{segment_id}_{source}",
        placeholder=text_placeholder,
    )
    return segment_id, clip, text_input


def _render_gemma_saved_csv(rows: list, title: str, filename: str, download_label: str, key: str):
    """Render an expander with a dataframe and CSV download for per-segment Gemma outputs."""
    if not rows:
        return
    with st.expander(f"{title} ({len(rows)})"):
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        st.download_button(
            download_label, data=buf.getvalue().encode("utf-8-sig"),
            file_name=filename, mime="text/csv", key=key,
        )


def _render_gemma_tools():
    st.title("Gemma tools")
    st.caption(
        "Run MSA mapping, punctuation, or summarization independently on any selected segment. "
        "Transcript review status does not restrict these tools."
    )
    videos = _videos()
    if not videos:
        st.info("No transcript records yet. Run the pipeline first.")
        return

    video_id = st.selectbox(
        "Recording", videos,
        index=videos.index(st.session_state["active_video"])
        if st.session_state.get("active_video") in videos else 0,
        key="gemma_tools_video",
    )
    try:
        clips = rs.load_clips(video_id, META, PROJECT_ROOT, include_unreviewed=True)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not load this recording: {exc}")
        return

    include_deleted = st.checkbox(
        "Include deleted segments", value=False, key=f"gemma_include_deleted_{video_id}"
    )
    available_clips = [
        clip for clip in clips
        if include_deleted or rs.status_of(clip) != "deleted"
    ]
    if not available_clips:
        st.info("This recording has no active segments.")
        return
    clip_by_id = {clip["segment_id"]: clip for clip in available_clips}
    display_segment = lambda sid: (
        f"{sid} · {rs.status_of(clip_by_id[sid])} · "
        f"{float(clip_by_id[sid].get('start_sec') or 0):.2f}–"
        f"{float(clip_by_id[sid].get('end_sec') or 0):.2f}s"
    )

    msa_col, punct_col, summary_col = st.columns(3, gap="large")
    with msa_col:
        msa_segment_id, msa_clip, msa_input = _gemma_segment_text_controls(
            video_id=video_id,
            clip_by_id=clip_by_id,
            display_segment=display_segment,
            prefix="msa",
            title="Dialect to MSA",
            subtitle="Choose one segment and a transcript source. This does not run summarization.",
            text_label="Text to map",
            text_placeholder="Paste or enter a transcript to map to MSA.",
        )
        if msa_clip.get("gemma_msa_text"):
            st.markdown(f"**Saved MSA equivalent:** {html.escape(msa_clip['gemma_msa_text'])}")
            if msa_clip.get("gemma_msa_model"):
                st.caption(f"Model: {html.escape(msa_clip['gemma_msa_model'])}")
        if st.button(
            "Generate MSA equivalent", key=f"gemma_msa_run_{video_id}_{msa_segment_id}",
            type="primary", disabled=not rs.clean_text(msa_input),
        ):
            processor = model = None
            assistant = None
            try:
                from src import arabic_assistant as assistant
                with st.spinner("Loading Gemma 4 and mapping this transcript to MSA…"):
                    processor, model, model_id = assistant.load_model()
                    msa_text = assistant.rewrite_to_msa(processor, model, msa_input)
                rs.save_msa_mapping(video_id, msa_segment_id, msa_text, model_id, META)
                st.success(f"MSA equivalent saved for {msa_segment_id}.")
                st.markdown(f"**MSA equivalent:** {html.escape(msa_text)}")
            except Exception as exc:
                st.error(f"Could not generate the MSA equivalent: {exc}")
            finally:
                if assistant is not None:
                    assistant.unload_model(model)

    with punct_col:
        punct_segment_id, punct_clip, punct_input = _gemma_segment_text_controls(
            video_id=video_id,
            clip_by_id=clip_by_id,
            display_segment=display_segment,
            prefix="punct",
            title="Punctuation",
            subtitle="Choose one segment and a transcript source. Adds Arabic punctuation without changing words.",
            text_label="Text to punctuate",
            text_placeholder="Paste or enter a transcript to punctuate.",
        )
        strict_punct = st.checkbox(
            "Strict word check",
            value=False,
            key=f"gemma_punct_strict_{video_id}_{punct_segment_id}",
            help="Fail instead of keeping a chunk unpunctuated if Gemma alters any words.",
        )
        if punct_clip.get("gemma_punctuated_text"):
            st.markdown(
                f"**Saved punctuated transcript:** {html.escape(punct_clip['gemma_punctuated_text'])}"
            )
            if punct_clip.get("gemma_punctuated_model"):
                st.caption(f"Model: {html.escape(punct_clip['gemma_punctuated_model'])}")
        if st.button(
            "Punctuate transcript", key=f"gemma_punct_run_{video_id}_{punct_segment_id}",
            type="primary", disabled=not rs.clean_text(punct_input),
        ):
            processor = model = None
            assistant = None
            try:
                from src import arabic_assistant as assistant
                with st.spinner("Loading Gemma 4 and punctuating this transcript…"):
                    processor, model, model_id = assistant.load_model()
                    punct_text = assistant.add_punctuation(
                        processor, model, punct_input, strict=strict_punct
                    )
                rs.save_punctuation(video_id, punct_segment_id, punct_text, model_id, META)
                st.success(f"Punctuated transcript saved for {punct_segment_id}.")
                st.markdown(f"**Punctuated transcript:** {html.escape(punct_text)}")
            except Exception as exc:
                st.error(f"Could not punctuate this transcript: {exc}")
            finally:
                if assistant is not None:
                    assistant.unload_model(model)

    with summary_col:
        st.subheader("Summarization")
        st.caption("Choose one or more segments. This does not run MSA mapping.")
        summary_segment_ids = st.multiselect(
            "Segments to summarize", list(clip_by_id),
            key=f"gemma_summary_segments_{video_id}",
            format_func=display_segment,
            placeholder="Select any active segments",
        )
        selected_summary_clips = [clip_by_id[sid] for sid in summary_segment_ids]
        summary_sources_by_id = {
            clip["segment_id"]: _gemma_transcript_sources(clip)
            for clip in selected_summary_clips
        }
        common_source_labels = sorted({
            label for sources in summary_sources_by_id.values() for label in sources
        })
        summary_source_options = ["Best available per segment", *common_source_labels]
        summary_source = st.selectbox(
            "Transcript source", summary_source_options,
            key=f"gemma_summary_source_{video_id}",
        )
        summary_transcripts = []
        skipped_summary_ids = []
        for clip in selected_summary_clips:
            sources = summary_sources_by_id[clip["segment_id"]]
            if summary_source == "Best available per segment":
                resolved_source, source_text = _gemma_best_transcript(clip, sources)
            else:
                resolved_source = summary_source
                source_text = sources.get(summary_source, "")
            if source_text:
                summary_transcripts.append({
                    "segment_id": clip["segment_id"],
                    "source": resolved_source,
                    "text": source_text,
                })
            else:
                skipped_summary_ids.append(clip["segment_id"])
        st.caption(f"Ready to summarize {len(summary_transcripts)} transcript(s).")
        if skipped_summary_ids:
            st.warning("No selected transcript source for: " + ", ".join(skipped_summary_ids))

        if st.button(
            "Generate Arabic summary", key=f"gemma_summary_run_{video_id}",
            type="primary", disabled=not summary_transcripts,
        ):
            processor = model = None
            assistant = None
            try:
                from src import arabic_assistant as assistant
                with st.spinner("Loading Gemma 4 and summarizing the selected transcripts…"):
                    processor, model, model_id = assistant.load_model()
                    summary_text = assistant.summarize_transcripts(
                        summary_transcripts, processor, model
                    )
                summary_path = META / f"{video_id}_gemma_summaries.json"
                try:
                    saved_summaries = json.loads(summary_path.read_text(encoding="utf-8"))
                    if not isinstance(saved_summaries, list):
                        saved_summaries = []
                except (OSError, json.JSONDecodeError):
                    saved_summaries = []
                snapshot = json.dumps(summary_transcripts, ensure_ascii=False, sort_keys=True)
                summary_id = hashlib.sha256(snapshot.encode("utf-8")).hexdigest()[:12]
                summary_data = {
                    "summary_id": summary_id,
                    "model": model_id,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "source_transcripts": summary_transcripts,
                    "summary": summary_text,
                }
                saved_summaries = [
                    item for item in saved_summaries
                    if item.get("summary_id") != summary_id
                ]
                saved_summaries.append(summary_data)
                summary_path.write_text(
                    json.dumps(saved_summaries, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                st.success("Arabic summary saved for the selected segments.")
                st.markdown(summary_text)
            except Exception as exc:
                st.error(f"Could not generate the Arabic summary: {exc}")
            finally:
                if assistant is not None:
                    assistant.unload_model(model)

    mapped_msa_rows = [
        {
            "Segment": clip["segment_id"],
            "Source file": clip.get("source_file") or "",
            "Transcript": _gemma_best_transcript(
                clip, _gemma_transcript_sources(clip)
            )[1],
            "MSA equivalent": clip.get("gemma_msa_text") or "",
            "Model": clip.get("gemma_msa_model") or "",
        }
        for clip in available_clips
        if rs.clean_text(clip.get("gemma_msa_text"))
    ]
    _render_gemma_saved_csv(
        mapped_msa_rows,
        title="Saved MSA mappings",
        filename=f"{video_id}_msa_mappings.csv",
        download_label="Download MSA mappings CSV",
        key=f"gemma_download_msa_{video_id}",
    )

    punctuated_rows = [
        {
            "Segment": clip["segment_id"],
            "Source file": clip.get("source_file") or "",
            "Transcript": _gemma_best_transcript(
                clip, _gemma_transcript_sources(clip)
            )[1],
            "Punctuated transcript": clip.get("gemma_punctuated_text") or "",
            "Model": clip.get("gemma_punctuated_model") or "",
        }
        for clip in available_clips
        if rs.clean_text(clip.get("gemma_punctuated_text"))
    ]
    _render_gemma_saved_csv(
        punctuated_rows,
        title="Saved punctuated transcripts",
        filename=f"{video_id}_punctuated_transcripts.csv",
        download_label="Download punctuated transcripts CSV",
        key=f"gemma_download_punct_{video_id}",
    )

    summary_path = META / f"{video_id}_gemma_summaries.json"
    if summary_path.exists():
        try:
            saved_summaries = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            saved_summaries = []
        if saved_summaries:
            st.markdown(f"### Saved summaries · {len(saved_summaries)}")
            for summary in reversed(saved_summaries):
                source_rows = summary.get("source_transcripts", [])
                source_ids = ", ".join(item.get("segment_id", "") for item in source_rows)
                with st.expander(f"{summary.get('generated_at', 'Saved summary')} · {source_ids}"):
                    st.markdown(summary.get("summary") or "No summary text.")
                    st.download_button(
                        "Download summary JSON",
                        data=json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8"),
                        file_name=f"{video_id}_summary_{summary.get('summary_id', 'saved')}.json",
                        mime="application/json",
                        key=f"gemma_download_summary_{video_id}_{summary.get('summary_id', 'saved')}",
                    )
    legacy_summary_path = META / f"{video_id}_review_summary.json"
    if legacy_summary_path.exists():
        try:
            legacy_summary = json.loads(legacy_summary_path.read_text(encoding="utf-8"))
            if legacy_summary.get("summary"):
                with st.expander("Earlier reviewed-transcript summary"):
                    st.markdown(legacy_summary["summary"])
                    st.download_button(
                        "Download earlier summary JSON",
                        data=legacy_summary_path.read_bytes(),
                        file_name=legacy_summary_path.name,
                        mime="application/json",
                        key=f"gemma_download_legacy_summary_{video_id}",
                    )
        except (OSError, json.JSONDecodeError):
            st.warning("The earlier reviewed-transcript summary could not be read.")


def _render_segments():
    st.title("Browse segments")
    st.caption(
        "Move through the recording in order, listen to each clip, and compare "
        "both model transcripts with the final transcript."
    )
    videos = _videos()
    if not videos:
        st.info("No transcript records yet. Run the pipeline first.")
        return
    video_id = st.selectbox("Recording", videos, key="browse_video")
    try:
        clips = rs.load_clips(
            video_id, META, PROJECT_ROOT, include_unreviewed=True
        )
    except (OSError, ValueError, KeyError) as exc:
        st.error(str(exc))
        return

    include_deleted = st.checkbox(
        "Include deleted segments", value=False, key=f"browse_deleted_{video_id}"
    )
    browse_clips = [
        clip for clip in clips
        if include_deleted or rs.status_of(clip) != "deleted"
    ]
    browse_filters = st.columns([2, 1, 1])
    segment_search = browse_filters[0].text_input(
        "Find a segment or transcript", key=f"browse_search_{video_id}",
        placeholder="Segment ID or transcript text",
    ).strip().casefold()
    transcript_status_options = ["All transcript statuses"] + sorted(
        {rs.status_of(clip) for clip in browse_clips}
    )
    selected_transcript_status = browse_filters[1].selectbox(
        "Transcript status", transcript_status_options,
        key=f"browse_transcript_status_{video_id}"
    )
    quality_status_options = ["All quality statuses"] + sorted({
        clip.get("quality_check_status") or "not_required" for clip in browse_clips
    })
    selected_quality_status = browse_filters[2].selectbox(
        "Quality check", quality_status_options,
        key=f"browse_quality_status_{video_id}"
    )
    if selected_transcript_status != "All transcript statuses":
        browse_clips = [
            clip for clip in browse_clips
            if rs.status_of(clip) == selected_transcript_status
        ]
    if selected_quality_status != "All quality statuses":
        browse_clips = [
            clip for clip in browse_clips
            if (clip.get("quality_check_status") or "not_required") == selected_quality_status
        ]
    if segment_search:
        browse_clips = [
            clip for clip in browse_clips
            if segment_search in " ".join(str(clip.get(field) or "") for field in (
                "segment_id", "final_transcript", "asr_a_text", "asr_b_text",
                "asr_c_text", "asr_d_text", "asr_e_text", "asr_f_text"
            )).casefold()
        ]
    if not browse_clips:
        st.info("No segments are available with these settings.")
        return

    segment_ids = [clip["segment_id"] for clip in browse_clips]
    state_key = f"browse_segment_{video_id}"
    if st.session_state.get(state_key) not in segment_ids:
        st.session_state[state_key] = segment_ids[0]
    clip_by_id = {clip["segment_id"]: clip for clip in browse_clips}
    format_by_id = {
        clip["segment_id"]: (
            f"{index + 1:04d} · {clip['segment_id']} · "
            f"{clip.get('start_sec') or 0:.2f}–{clip.get('end_sec') or 0:.2f}s"
        )
        for index, clip in enumerate(browse_clips)
    }

    previous, selector, following = st.columns([1, 6, 1])
    current_index = segment_ids.index(st.session_state[state_key])
    previous.button(
        "← Previous",
        key=f"browse_previous_{video_id}",
        disabled=current_index == 0,
        on_click=_step_browse_segment,
        args=(state_key, segment_ids, -1),
        use_container_width=True,
    )
    selector.selectbox(
        "Segment",
        segment_ids,
        key=state_key,
        format_func=lambda sid: format_by_id[sid],
        label_visibility="collapsed",
    )
    following.button(
        "Next →",
        key=f"browse_next_{video_id}",
        disabled=current_index >= len(segment_ids) - 1,
        on_click=_step_browse_segment,
        args=(state_key, segment_ids, 1),
        use_container_width=True,
    )

    selected_id = st.session_state[state_key]
    clip = clip_by_id[selected_id]
    index = segment_ids.index(selected_id)
    start = clip.get("start_sec") or 0.0
    end = clip.get("end_sec") or start
    st.subheader(f"Segment {index + 1} of {len(browse_clips)} · {selected_id}")
    st.caption(
        f"{start:.3f}–{end:.3f}s · "
        f"{clip.get('label') or clip.get('region_label') or 'unlabeled'} · "
        f"Transcript: {rs.status_of(clip)} · "
        f"Quality check: {clip.get('quality_check_status') or 'not_required'}"
    )
    boundary_method = clip.get("boundary_method") or "unknown"
    boundary_name = {
        "energy_pause_v2": "detected pause",
        "whisper_word_timestamps_v1": "Whisper word timestamp",
    }.get(boundary_method, boundary_method.replace("_", " "))
    st.caption(f"Boundary method: {boundary_name} · Check: {clip.get('boundary_check') or 'not recorded'}")

    source_audio = _source_wav(video_id)
    if source_audio and end > start:
        timeline = _timeline_figure(source_audio, start, end)
        if timeline is not None:
            st.pyplot(timeline, use_container_width=True)
            plt.close(timeline)
        payload = _audio_bytes(source_audio, start, end)
        if payload:
            _audio_player(payload, 1.0)
    else:
        audio_path = Path(clip["audio_abspath"]) if clip.get("audio_abspath") else None
        if audio_path and audio_path.is_file():
            _audio_player(audio_path.read_bytes(), 1.0)
        else:
            st.warning("Audio file is unavailable for this segment.")

    transcript_items = [
        ("Model A · faster-whisper", clip.get("asr_a_language"), clip.get("asr_a_text")),
        (f"Model B · {clip.get('asr_b_engine') or 'Cohere'}", clip.get("asr_b_language"), clip.get("asr_b_text")),
        (f"Model C · {clip.get('asr_c_engine') or 'Gemma 4'}", clip.get("asr_c_language") or "ar", clip.get("asr_c_text")),
        (f"Model D · {clip.get('asr_d_engine') or 'Gemini'}", clip.get("asr_d_language") or "ar", clip.get("asr_d_text")),
        (f"Model F · {clip.get('asr_f_engine') or 'Jais-ASR'}", clip.get("asr_f_language") or "EG", clip.get("asr_f_text")),
        ("Gemma · MSA suggestion", "ar", clip.get("gemma_msa_text")),
        ("Gemma · Punctuated", "ar", clip.get("gemma_punctuated_text")),
        ("Final transcript", None, clip.get("final_transcript")),
    ]
    for offset in range(0, len(transcript_items), 4):
        transcript_columns = st.columns(min(4, len(transcript_items) - offset))
        for column, (title, language, transcript) in zip(
            transcript_columns, transcript_items[offset:offset + 4]
        ):
            language = language or ""
            direction = "rtl" if language.startswith("ar") else "ltr"
            alignment = "right" if language.startswith("ar") else "left"
            column.markdown(f"**{html.escape(title)}**")
            if language:
                column.caption(language)
            column.markdown(
                f"<div style='direction:{direction};text-align:{alignment};min-height:8rem;"
                "padding:.6rem;border:1px solid rgba(128,128,128,.35);border-radius:8px;"
                f"white-space:pre-wrap'>{html.escape(rs.clean_text(transcript) or '—')}</div>",
                unsafe_allow_html=True,
            )

    rows = [
        {
            "segment_id": item["segment_id"],
            "start": item.get("start_sec"),
            "end": item.get("end_sec"),
            "label": item.get("label") or item.get("region_label"),
            "Transcript review": rs.status_of(item),
            "Quality check": item.get("quality_check_status") or "not_required",
            "Quality flags": ", ".join(item.get("quality_flags") or []),
            "Transcript normalization notes": ", ".join(item.get("normalization_flags") or []),
            "Model A": item.get("asr_a_text"),
            "Model B": item.get("asr_b_text"),
            "Model C · Gemma 4": item.get("asr_c_text"),
            "Model D · Gemini": item.get("asr_d_text"),
            "Model F · Jais-ASR": item.get("asr_f_text"),
            "Gemma · MSA": item.get("gemma_msa_text"),
            "Gemma · Punctuated": item.get("gemma_punctuated_text"),
            "Final": item.get("final_transcript"),
        }
        for item in browse_clips
    ]
    with st.expander("All segments in this recording"):
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    csv_file = rs.csv_path(video_id, META)
    if csv_file.exists():
        st.download_button("Download CSV", csv_file.read_bytes(), csv_file.name, "text/csv")


def _render_diarization():
    st.title("Speaker diarization and turns")
    st.caption(
        "Detect speaker turns from the recording audio with pyannote, then choose an ASR "
        "model to transcribe each turn. This runs independently of the main pipeline."
    )
    videos = _videos()
    if not videos:
        st.info("Run the pipeline first to create a recording and transcript segments.")
        return

    video_id = st.selectbox("Recording", videos, key="diarization_video")
    audio_path = _source_wav(video_id)
    manifest_path = META / f"{video_id}_segments.json"
    transcripts_path = META / f"{video_id}_transcripts.json"
    if not audio_path:
        st.error("The processed recording audio could not be found.")
        return
    if not manifest_path.is_file() or not transcripts_path.is_file():
        st.info("This recording has no segment/transcript manifest yet. Run the pipeline first.")
        return

    engine_labels = {
        "whisper": "Whisper · faster-whisper (local)",
        "cohere": "Cohere Transcribe Arabic (local)",
        "gemma": "Gemma 4 audio ASR (local)",
        "gemini": "Gemini audio ASR (API)",
        "jais": "Jais-ASR (local server)",
    }
    engine = st.selectbox(
        "ASR model for speaker turns", list(engine_labels),
        format_func=lambda value: engine_labels[value],
        key=f"diarization_engine_{video_id}",
    )
    engine_ready = True
    language = st.selectbox(
        "Transcription language", ["auto", "ar", "en"], index=0,
        format_func={"auto": "Auto-detect", "ar": "Arabic", "en": "English"}.get,
        key=f"diarization_language_{video_id}",
    )
    if engine == "gemini":
        ready, note = asr_transcriber.gemini_setup_status()
        engine_ready = ready
        (st.success if ready else st.warning)(note)
    elif engine == "jais":
        ready, note = asr_transcriber.jais_asr_setup_status()
        engine_ready = ready
        (st.success if ready else st.warning)(note)
    elif engine == "gemma":
        st.caption("Gemma audio accepts turns up to 30 seconds; longer turns are saved with an error and skipped.")
    elif engine == "cohere":
        st.caption("Cohere is loaded once for the selected run. For mixed-language audio, choose Arabic or English explicitly.")

    speaker_cols = st.columns(3)
    min_speakers = speaker_cols[0].number_input(
        "Minimum speakers (0 = automatic)", min_value=0, max_value=30, value=0,
        key=f"diarization_min_speakers_{video_id}",
    )
    max_speakers = speaker_cols[1].number_input(
        "Maximum speakers (0 = automatic)", min_value=0, max_value=30, value=0,
        key=f"diarization_max_speakers_{video_id}",
    )
    device = speaker_cols[2].selectbox(
        "Diarization device", ["auto", "cuda", "cpu"],
        format_func={"auto": "Automatic", "cuda": "GPU", "cpu": "CPU"}.get,
        key=f"diarization_device_{video_id}",
    )
    if min_speakers and max_speakers and min_speakers > max_speakers:
        st.error("Minimum speaker count cannot exceed maximum speaker count.")
    else:
        if st.button(
            "Run diarization and transcribe turns", type="primary",
            key=f"run_diarization_{video_id}", disabled=not engine_ready,
        ):
            try:
                from src import diarizer

                with st.status("Running speaker diarization and turn transcription…", expanded=True) as status:
                    status.write("Detecting speaker turns across the recording with pyannote…")
                    result = diarizer.diarize_recording(
                        audio_path,
                        min_speakers=int(min_speakers) or None,
                        max_speakers=int(max_speakers) or None,
                        device=device,
                    )
                    diarizer.save_diarization(video_id, result, metadata_dir=META)
                    source_segments = json.loads(manifest_path.read_text(encoding="utf-8"))
                    mapped = diarizer.map_turns_to_segments(result.get("turns", []), source_segments)

                    def persist_turns(mapped_segments):
                        manifest_path.write_text(
                            json.dumps(mapped_segments, ensure_ascii=False, indent=2), encoding="utf-8"
                        )
                        current_records = asr_transcriber.load_records(transcripts_path)
                        current_turns = {
                            item["segment_id"]: item.get("speaker_turns", [])
                            for item in mapped_segments
                        }
                        for current_record in current_records:
                            if current_record.get("segment_id") in current_turns:
                                current_record["speaker_turns"] = current_turns[current_record["segment_id"]]
                                current_record["speaker_turn_asr_engine"] = engine
                        asr_transcriber.save_records(transcripts_path, current_records)
                        rs.ensure_csv(video_id, META)
                        rs.save_generated_speaker_turns(video_id, current_turns, META)
                        return current_turns

                    # Keep the speaker boundaries available even if a selected ASR
                    # engine fails while loading or responding.
                    turns_by_id = persist_turns(mapped)

                    def show_turn_progress(index, total, segment_id, turn):
                        error = turn.get("transcription_error")
                        suffix = f" · skipped: {error}" if error else ""
                        status.write(f"Transcribing speaker turn {index}/{total} · {segment_id}{suffix}")

                    status.write(f"Transcribing speaker turns with {engine_labels[engine]}…")
                    mapped = diarizer.transcribe_turns_with_engine(
                        audio_path, mapped, engine=engine, language=language,
                        progress_callback=show_turn_progress,
                    )
                    turns_by_id = persist_turns(mapped)
                    errors = sum(
                        bool(turn.get("transcription_error"))
                        for item in mapped for turn in item.get("speaker_turns", [])
                    )
                    status.update(label="Diarization and turn transcription complete", state="complete", expanded=False)
                st.success(
                    f"Found {len(result.get('speakers', []))} speakers and "
                    f"{len(result.get('turns', []))} turns."
                    + (f" {errors} turns could not be transcribed; their error is shown below." if errors else "")
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Diarization or turn transcription failed: {exc}")

    try:
        clips = rs.load_clips(video_id, META, PROJECT_ROOT, include_unreviewed=True)
    except (OSError, ValueError, KeyError) as exc:
        st.error(str(exc))
        return
    clips_with_turns = [clip for clip in clips if clip.get("speaker_turns")]
    st.divider()
    st.subheader("Review speaker turns")
    if not clips_with_turns:
        st.info("No speaker turns saved yet. Run diarization above to generate them.")
        return

    clips_by_id = {clip["segment_id"]: clip for clip in clips_with_turns}
    turn_segment_id = st.selectbox(
        "Segment", list(clips_by_id),
        format_func=lambda sid: (
            f"{sid} · {float(clips_by_id[sid].get('start_sec') or 0):.2f}s"
        ),
        key=f"diarization_review_segment_{video_id}",
    )
    clip = clips_by_id[turn_segment_id]
    clip_start = float(clip.get("start_sec") or 0.0)
    clip_end = float(clip.get("end_sec") or clip_start)
    st.markdown(f"**{turn_segment_id} · {clip_start:.2f}–{clip_end:.2f}s**")
    segment_audio = _audio_bytes(audio_path, clip_start, clip_end)
    if segment_audio:
        _audio_player(segment_audio, 1.0)
    st.caption(f"Selected ASR: {clip.get('speaker_turn_asr_engine') or 'legacy Whisper turn transcription'}")

    edited_turns = []
    for turn_index, turn in enumerate(clip.get("speaker_turns", [])):
        turn_start = float(turn.get("start_sec", 0.0))
        turn_end = float(turn.get("end_sec", turn_start))
        st.markdown(f"**Turn {turn_index + 1} · {turn_start:.2f}–{turn_end:.2f}s**")
        if turn.get("overlaps_other_speaker"):
            st.caption("Overlapping speech detected · verify the speaker and transcript.")
        if turn.get("transcription_error"):
            st.warning(str(turn["transcription_error"]))
        cols = st.columns([1, 3])
        speaker_id = cols[0].text_input(
            "Speaker ID", value=str(turn.get("speaker_id") or "unknown"),
            key=f"diarization_speaker_{turn_segment_id}_{turn_index}",
        ).strip() or "unknown"
        text = cols[1].text_area(
            "What they said", value=turn.get("text", ""), height=75,
            key=f"diarization_text_{turn_segment_id}_{turn_index}",
        )
        edited_turns.append({**turn, "speaker_id": speaker_id, "text": text})
    reviewer = st.text_input("Reviewer name", key=f"diarization_reviewer_{video_id}")
    if st.button("Save turn corrections", key=f"diarization_save_turns_{turn_segment_id}", disabled=not reviewer.strip()):
        try:
            rs.save_speaker_turns(video_id, turn_segment_id, edited_turns, reviewer, metadata_dir=META)
            st.success(f"Speaker-turn corrections saved for {turn_segment_id}.")
            st.rerun()
        except (ValueError, KeyError, OSError) as exc:
            st.error(str(exc))

    turn_rows = [
        {
            "segment_id": item["segment_id"],
            "source_file": item.get("source_file") or "",
            "start": turn.get("start_sec"),
            "end": turn.get("end_sec"),
            "speaker_id": turn.get("speaker_id"),
            "text": turn.get("text"),
            "engine": turn.get("transcription_engine"),
            "overlap": turn.get("overlaps_other_speaker", False),
        }
        for item in clips_with_turns for turn in item.get("speaker_turns", [])
    ]
    turns_df = pd.DataFrame(turn_rows)
    st.markdown(f"#### All speaker turns · {len(turns_df)}")
    st.dataframe(turns_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download speaker-turn CSV", turns_df.to_csv(index=False).encode("utf-8-sig"),
        f"{video_id}_speaker_turns.csv", "text/csv", key=f"diarization_download_turns_{video_id}",
    )


def _render_analysis():
    st.title("Audio and region analysis")
    plots_dir = PROJECT_ROOT / "outputs" / "plots"
    regions_dir = PROJECT_ROOT / "data" / "processed"
    region_files = sorted(regions_dir.glob("*_regions.json")) if regions_dir.exists() else []
    if not region_files:
        st.info("Run the pipeline to generate spectrograms and classified regions.")
        return

    path = st.selectbox(
        "Classified recording",
        region_files,
        format_func=lambda value: value.name.removesuffix("_regions.json"),
    )
    video_id = path.name.removesuffix("_regions.json")
    try:
        regions = json.loads(path.read_text(encoding="utf-8"))
        if not regions:
            st.info("No regions were classified for this recording.")
            return

        audio_source = _source_wav(video_id)
        left, right = st.columns(2)
        with left:
            st.subheader("Spectrogram and region labels")
            if audio_source:
                audio_duration = sf.info(str(audio_source)).duration
                preview_start = st.number_input(
                    "Preview start (seconds)", min_value=0.0,
                    max_value=max(0.0, float(audio_duration) - 1.0),
                    value=min(60.0, max(0.0, float(audio_duration) - 10.0)),
                    step=1.0,
                    key=f"region_preview_start_{video_id}",
                )
                figure = _region_spectrogram(audio_source, regions, preview_start)
                if figure is not None:
                    st.pyplot(figure, use_container_width=True)
                    plt.close(figure)
            else:
                st.info("Source audio is unavailable for this recording.")
        with right:
            st.subheader("Amplitude envelope")
            envelopes = sorted(plots_dir.glob(f"*{video_id}*_envelope.png")) if plots_dir.exists() else []
            if envelopes:
                st.image(str(envelopes[-1]), caption=envelopes[-1].name, use_container_width=True)
            else:
                st.info("No envelope plot is available for this recording.")

        st.markdown("#### Correct region labels and boundaries")
        st.caption("Changes update the saved region manifest and an append-only region audit CSV. Existing segment audio is not regenerated by this editor.")
        editable = pd.DataFrame([
            {"start_sec": row.get("start_sec", 0.0),
             "end_sec": row.get("end_sec", 0.0),
             "label": row.get("label", "mixed")}
            for row in regions
        ])
        changed = st.data_editor(
            editable,
            hide_index=True,
            use_container_width=True,
            num_rows="fixed",
            key=f"regions_editor_{video_id}",
            column_config={
                "start_sec": st.column_config.NumberColumn("Start (s)", min_value=0.0, step=0.05, format="%.3f"),
                "end_sec": st.column_config.NumberColumn("End (s)", min_value=0.0, step=0.05, format="%.3f"),
                "label": st.column_config.SelectboxColumn("Region label", options=["speech", "silence", "music", "mixed"], required=True),
            },
        )
        editor_reviewer = st.text_input("Your name (region audit)", key="region_reviewer").strip()
        if st.button("Save region corrections", key=f"save_regions_{video_id}", type="primary"):
            if not editor_reviewer:
                st.error("Enter your name so region changes are attributable.")
                return
            updated = []
            events = []
            previous_end = -1.0
            duration = sf.info(str(audio_source)).duration if audio_source else None
            for index, row in enumerate(changed.to_dict("records")):
                start, end = float(row["start_sec"]), float(row["end_sec"])
                label = str(row["label"])
                if start < 0 or end <= start or start < previous_end:
                    st.error("Region times must be valid, ordered, and non-overlapping.")
                    return
                if duration is not None and end > duration:
                    st.error("A region boundary extends past the source audio duration.")
                    return
                previous_end = end
                original = regions[index]
                revised = dict(original)
                revised.update({"start_sec": round(start, 3), "end_sec": round(end, 3), "label": label})
                updated.append(revised)
                if (float(original.get("start_sec", 0)) != start
                        or float(original.get("end_sec", 0)) != end
                        or original.get("label") != label):
                    stamp = datetime.now(timezone.utc).isoformat()
                    event = {
                        "changed_at": stamp,
                        "changed_by": editor_reviewer,
                        "video_id": video_id,
                        "region_index": index,
                        "before_start": original.get("start_sec", ""),
                        "before_end": original.get("end_sec", ""),
                        "before_label": original.get("label", ""),
                        "after_start": round(start, 3),
                        "after_end": round(end, 3),
                        "after_label": label,
                    }
                    revised.setdefault("human_changes", []).append(event)
                    events.append(event)
            if not events:
                st.info("No region values changed.")
                return
            try:
                audit_path = META / f"{video_id}_region_changes.csv"
                audit_path.parent.mkdir(parents=True, exist_ok=True)
                fields = list(events[0])
                is_new = not audit_path.exists()
                with audit_path.open("a", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
                    if is_new:
                        writer.writeheader()
                    writer.writerows(events)
                temporary = path.with_name(path.name + ".tmp")
                temporary.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")
                temporary.replace(path)
                updated_segments = 0
                if rs.csv_path(video_id, META).exists():
                    clips = rs.load_clips(video_id, META, PROJECT_ROOT)
                    for clip in clips:
                        if rs.status_of(clip) == "deleted":
                            continue
                        midpoint = ((clip.get("start_sec") or 0) + (clip.get("end_sec") or 0)) / 2
                        matching = next((r for r in updated if r["start_sec"] <= midpoint < r["end_sec"]), None)
                        if not matching or matching.get("label") not in LABELS:
                            continue
                        if clip.get("label") == matching.get("label"):
                            continue
                        rs.update_review(
                            video_id=video_id,
                            segment_id=clip["segment_id"],
                            status=rs.status_of(clip),
                            final_transcript=clip.get("final_transcript"),
                            label=matching["label"],
                            quality=clip.get("quality"),
                            changed_by=editor_reviewer,
                            start=clip.get("start_sec"),
                            end=clip.get("end_sec"),
                            snr=clip.get("snr_wada_db"),
                            audio_file=clip.get("audio_path") or "",
                            metadata_dir=META,
                        )
                        updated_segments += 1
                st.session_state["region_notice"] = (
                    f"Saved {len(events)} region change(s) and appended the CSV audit. "
                    f"Updated {updated_segments} overlapping segment label(s) in the review CSV."
                )
                st.rerun()
            except OSError as exc:
                st.error(f"Could not save region corrections: {exc}")
        notice = st.session_state.pop("region_notice", None)
        if notice:
            st.success(notice)
        full_frame = pd.DataFrame(regions)
        if not full_frame.empty:
            full_frame["duration_sec"] = (full_frame["end_sec"] - full_frame["start_sec"]).round(3)
            with st.expander("Classifier confidence and method"):
                columns = [c for c in ("start_sec", "end_sec", "duration_sec", "label", "confidence", "method") if c in full_frame]
                st.dataframe(full_frame[columns], use_container_width=True, hide_index=True)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        st.error(f"Could not read or edit region records: {exc}")


SNR_UPLOAD_TYPES = ["wav", "flac", "ogg", "mp3"]
SNR_CLEAN_DB = 20.0       # same rule the review page uses for the initial "clean" tag
SNR_DISAGREE_DB = 6.0     # WADA vs frame-energy gap that deserves a listen


@st.cache_data(show_spinner=False)
def _decode_upload(payload: bytes):
    """Decode an uploaded file to 16 kHz mono float64. Returns (audio, native_sr, channels)."""
    data, native_sr = sf.read(io.BytesIO(payload), dtype="float64", always_2d=False)
    channels = 1 if data.ndim == 1 else data.shape[1]
    return prepare_audio(data, native_sr), int(native_sr), int(channels)


@st.cache_data(show_spinner=False)
def _decode_local_audio(path_str: str, mtime_ns: int):
    """Decode a local audio file to 16 kHz mono float64, falling back to ffmpeg if needed."""
    try:
        data, native_sr = sf.read(path_str, dtype="float64", always_2d=False)
        channels = 1 if data.ndim == 1 else data.shape[1]
        return prepare_audio(data, native_sr), int(native_sr), int(channels)
    except RuntimeError:
        data, native_sr = load_cut_audio(Path(path_str))
        return prepare_audio(data, native_sr), int(native_sr), 1


def _snr_profile_figure(audio, noise_power):
    """Frame energy (dB) over time, with the noise floor and active-speech frames marked."""
    powers, floor, active = frame_energy_profile(audio, noise_power=noise_power)
    if powers.size == 0:
        return None
    frame_sec = FRAME_SIZE_SAMPLES / EXPECTED_SAMPLE_RATE
    times = (np.arange(powers.size) + 0.5) * frame_sec
    db = 10.0 * np.log10(np.maximum(powers, 1e-12))
    floor_db = 10.0 * math.log10(floor)
    figure, axis = plt.subplots(figsize=(12, 2.4))
    axis.plot(times, db, color="#56c5b5", linewidth=1.1, alpha=.85)
    axis.scatter(times[active], db[active], s=14, color="#e15b70", label="Active speech frames", zorder=3)
    axis.axhline(floor_db, color="#f0b429", linewidth=1.2, label=f"Noise floor ({floor_db:.1f} dBFS)")
    axis.axhline(floor_db + SPEECH_MARGIN_DB, color="#f0b429", linewidth=.9, linestyle="--",
                 label=f"Speech threshold (+{SPEECH_MARGIN_DB:.0f} dB)")
    axis.set_xlim(0, powers.size * frame_sec)
    axis.set_xlabel("Time (seconds)")
    axis.set_ylabel("Frame power (dBFS)")
    axis.grid(alpha=.16)
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=8, ncol=3)
    figure.tight_layout()
    return figure


def _render_snr_check():
    """Standalone SNR check: upload clips and score them without running the pipeline."""
    st.markdown(
        """<section class="cs-hero">
          <div class="cs-eyebrow">CORPUS STUDIO  /  QUICK TOOLS</div>
          <h1>SNR check</h1>
          <p>Drop in one or more audio clips and get the same two SNR estimates the pipeline computes (WADA and frame-energy), without ingesting, classifying or transcribing anything. Nothing is saved to the corpus.</p>
          <div class="cs-hero-meta">
            <span class="cs-chip">◎ WADA-SNR (blind)</span>
            <span class="cs-chip">⌁ Frame-energy SNR</span>
            <span class="cs-chip">✦ Any sample rate, resampled to 16 kHz</span>
          </div>
        </section>""",
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.85, 1], gap="large")
    with left:
        st.markdown('<div class="cs-panel-title"><span class="cs-icon">↑</span> Audio clips</div><p class="cs-panel-sub">WAV, FLAC, OGG or MP3. Stereo is averaged to mono.</p>', unsafe_allow_html=True)
        uploads = st.file_uploader(
            "Audio clips", type=SNR_UPLOAD_TYPES, accept_multiple_files=True,
            key="snr_check_files", label_visibility="collapsed",
        )
        paths_text = st.text_area(
            "Or enter local clip / folder paths (one per line)",
            height=80,
            placeholder="C:\\Data\\segments\\clip_001.wav\nC:\\Data\\segments\\",
            key="snr_check_paths",
            help="All audio files in listed folders will be included.",
        )
        with st.expander("Noise reference (optional)"):
            st.caption(
                "The pipeline measures the noise floor from the recording's silence regions. "
                "Upload a few seconds of room tone / background-only audio to do the same here; "
                "otherwise the quietest 10% of frames inside each clip are used."
            )
            noise_upload = st.file_uploader(
                "Noise clip", type=SNR_UPLOAD_TYPES, key="snr_check_noise",
                label_visibility="collapsed",
            )
    with right:
        st.markdown(
            '<div class="cs-info-panel"><div class="cs-info-kicker">How to read it</div>'
            '<div class="cs-info-title">Two methods, two failure modes</div>'
            '<div class="cs-info-copy"><b>WADA</b> is blind and can be fooled by music or reverberation. '
            '<b>Frame-energy</b> needs genuinely quiet frames; on speech-only clips it usually under-reads unless you supply a noise reference. '
            f'When they differ by more than {SNR_DISAGREE_DB:.0f} dB, listen to the clip. '
            f'The review page tags a clip "clean" at WADA ≥ {SNR_CLEAN_DB:.0f} dB.</div></div>',
            unsafe_allow_html=True,
        )

    local_inputs = [
        line.strip().strip('"').strip("'")
        for line in (paths_text or "").splitlines()
        if line.strip()
    ]
    if not uploads and not local_inputs:
        st.info("Upload one or more clips or enter a local clip/folder path to see their SNR.")
        return

    local_files = []
    if local_inputs:
        try:
            local_files = collect_segment_files(local_inputs)
        except (FileNotFoundError, ValueError) as exc:
            st.error(str(exc))
            if not uploads:
                return

    noise_power = None
    noise_ref = None
    if noise_upload is not None:
        try:
            noise_audio, _, _ = _decode_upload(noise_upload.getvalue())
        except (RuntimeError, ValueError) as exc:
            st.error(f"Could not read the noise clip ({noise_upload.name}): {exc}")
            return
        if noise_audio.size == 0 or not float(np.max(np.abs(noise_audio))) > 0.0:
            st.error("The noise clip is empty or digitally silent, so it cannot be used as a reference.")
            return
        if noise_audio.size < EXPECTED_SAMPLE_RATE // 2:
            st.warning("The noise clip is shorter than 0.5 s; the noise-floor estimate may be unreliable.")
        noise_power = float(np.mean(noise_audio ** 2))
        noise_ref = "uploaded_noise_clip"

    items = [
        {"name": upload.name, "upload": upload, "local_path": None}
        for upload in (uploads or [])
    ] + [
        {"name": path.name, "upload": None, "local_path": path}
        for path in local_files
    ]

    rows, details = [], []
    for item in items:
        name = item["name"]
        try:
            if item["upload"] is not None:
                audio, native_sr, channels = _decode_upload(item["upload"].getvalue())
            else:
                local_path = item["local_path"]
                audio, native_sr, channels = _decode_local_audio(
                    str(local_path), local_path.stat().st_mtime_ns
                )
        except (RuntimeError, ValueError, OSError) as exc:
            st.error(f"Could not read {name}: {str(exc).rstrip('.')}. If this is an MP3, it needs libsndfile 1.1 or newer (or ffmpeg for local files); converting to WAV always works.")
            continue
        if audio.size == 0:
            st.error(f"{name} contains no audio.")
            continue
        record = estimate_snr_for_audio(audio, noise_power=noise_power, name=name, noise_ref=noise_ref)
        wada, seg = record["snr_wada_db"], record["snr_segmental_db"]
        notes = []
        if wada is None:
            notes.append("WADA unavailable (silent or empty audio)")
        if seg is None:
            notes.append("frame-energy SNR unavailable (under 0.2 s, no frames above the noise floor, or speech not above noise)")
        if wada is not None and seg is not None and abs(wada - seg) > SNR_DISAGREE_DB:
            notes.append(f"methods disagree by {abs(wada - seg):.1f} dB: listen to this clip")
        record.update({
            "duration_sec": round(audio.size / EXPECTED_SAMPLE_RATE, 2),
            "native_sample_rate_hz": native_sr,
            "channels": channels,
            "pipeline_quality_tag": "" if wada is None else ("clean" if wada >= SNR_CLEAN_DB else "noisy"),
            "notes": "; ".join(notes),
        })
        rows.append(record)
        details.append((item, audio, record, notes))

    if not rows:
        return

    st.markdown('<div class="cs-section-head"><h3>Results</h3><span>dB, higher is cleaner</span></div>', unsafe_allow_html=True)
    if noise_power is None:
        st.caption("Noise floor: quietest 10% of frames inside each clip. Upload a noise reference above to match the pipeline's room-tone method.")
    else:
        st.caption(f"Noise floor: uploaded noise clip ({10.0 * math.log10(max(noise_power, 1e-12)):.1f} dBFS).")

    columns = ["segment_id", "duration_sec", "snr_wada_db", "snr_segmental_db", "pipeline_quality_tag",
               "native_sample_rate_hz", "channels", "snr_noise_ref", "notes"]
    frame = pd.DataFrame(rows)[columns].rename(columns={"segment_id": "file"})
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.download_button(
        "Download results (CSV)",
        frame.to_csv(index=False).encode("utf-8-sig"),
        file_name="snr_check.csv", mime="text/csv", key="snr_check_csv",
    )

    st.markdown('<div class="cs-section-head"><h3>Per-clip detail</h3><span>Frame energy over time</span></div>', unsafe_allow_html=True)
    for index, (item, audio, record, notes) in enumerate(details):
        with st.expander(item["name"], expanded=len(details) == 1):
            metrics = st.columns(3)
            wada, seg = record["snr_wada_db"], record["snr_segmental_db"]
            metrics[0].metric("WADA SNR", "n/a" if wada is None else f"{wada:.2f} dB")
            metrics[1].metric("Frame-energy SNR", "n/a" if seg is None else f"{seg:.2f} dB")
            metrics[2].metric("Duration", f"{record['duration_sec']:.2f} s")
            for note in notes:
                st.warning(note[0].upper() + note[1:])
            if item["upload"] is not None:
                st.audio(item["upload"].getvalue(), format=item["upload"].type or "audio/wav")
            else:
                st.audio(str(item["local_path"]))
            figure = _snr_profile_figure(audio, noise_power)
            if figure is None:
                st.caption("Clip is shorter than one 50 ms frame, so there is no energy profile to plot.")
            else:
                st.pyplot(figure, use_container_width=True)
                plt.close(figure)

with st.sidebar:
    st.markdown('<div style="display:flex;align-items:center;gap:.65rem;margin:.15rem 0 1.35rem"><div style="width:2.45rem;height:2.45rem;display:grid;place-items:center;border-radius:12px;background:linear-gradient(145deg,#e15b70,#a84a6c);font-size:1.25rem">🎙</div><div><div style="font-size:1.02rem;font-weight:800;color:#edf1f7;letter-spacing:-.02em">Corpus Studio</div><div style="font-size:.67rem;color:#91a0b5;letter-spacing:.12em">SPEECH DATA WORKSPACE</div></div></div>', unsafe_allow_html=True)
    st.caption("WORKSPACE NAVIGATION")
    page = st.radio(
        "Workspace",
        ["Run pipeline", "Review and export", "Browse segments", "Speaker diarization", "Gemma tools", "Quick transcribe", "Audio analysis", "SNR check", "Cut checker", "Repetitions"],
        key="workspace_page",
        label_visibility="collapsed",
    )
    st.divider()
    st.divider()
    st.caption("CORPUS AT A GLANCE")
    video_count = len(_videos())
    segment_dir = PROJECT_ROOT / "data" / "segments"
    segment_count = len(list(segment_dir.glob("*.wav"))) if segment_dir.exists() else 0
    metric_cols = st.columns(2)
    metric_cols[0].metric("Recordings", video_count)
    metric_cols[1].metric("Audio clips", segment_count)

if page == "Run pipeline":
    _render_pipeline()
elif page == "Review and export":
    _render_review()
elif page == "Browse segments":
    _render_segments()
elif page == "Speaker diarization":
    _render_diarization()
elif page == "Gemma tools":
    _render_gemma_tools()
elif page == "Quick transcribe":
    render_quick_transcribe()
elif page == "SNR check":
    _render_snr_check()
elif page == "Cut checker":
    render_cut_checker()
elif page == "Repetitions":
    render_repetitions(META)
else:
    _render_analysis()