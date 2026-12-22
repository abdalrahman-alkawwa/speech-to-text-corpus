"""
Reproducible analysis and publication-grade figure generator for the IEEE
technical report on Arabic speech segmentation quality across SNR regimes.

Excludes synthetic/merged test corpora: seg_46f5e6413081 and seg_d697a2ecd090.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.cut_checker import analyse_audio, frame_energy_db, FRAME_SEC

META_DIR = PROJECT_ROOT / "metadata"
DOC_DIR = PROJECT_ROOT / "documentation"
FIG_DIR = DOC_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDED_VIDEOS = {"seg_46f5e6413081", "seg_d697a2ecd090"}

# IEEE publication matplotlib styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Georgia"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# Colorblind-safe Okabe-Ito inspired academic palette
C_NAVY = "#1B365D"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_VERMILION = "#D55E00"
C_PURPLE = "#CC79A7"
C_GRAY = "#5C6670"


def load_real_dataset() -> pd.DataFrame:
    rows = []
    for sf_path in sorted(META_DIR.glob("*_segments.json")):
        vid = sf_path.name.replace("_segments.json", "")
        if vid in EXCLUDED_VIDEOS:
            continue
        with open(sf_path, encoding="utf-8") as f:
            segs = json.load(f)
        with open(META_DIR / f"{vid}_snr.json", encoding="utf-8") as f:
            snr_map = {x["segment_id"]: x for x in json.load(f)}
        with open(META_DIR / f"{vid}.json", encoding="utf-8") as f:
            vmeta = json.load(f)

        for s in segs:
            sid = s["segment_id"]
            wav_path = PROJECT_ROOT / s["audio_path"]
            audio, sr = sf.read(wav_path, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)

            rel_words = []
            for w in (s.get("whisper_word_timestamps") or []):
                ws = w.get("start", w.get("start_sec"))
                we = w.get("end", w.get("end_sec"))
                wt = w.get("word", w.get("text", ""))
                if ws is not None and we is not None:
                    if ws >= s["start_sec"] - 0.5 and we <= s["end_sec"] + 0.5:
                        rel_words.append({
                            "start": max(0.0, ws - s["start_sec"]),
                            "end": max(0.0, we - s["start_sec"]),
                            "text": wt,
                        })
                    elif ws <= s["duration_sec"] + 0.5:
                        rel_words.append({"start": ws, "end": we, "text": wt})

            res = analyse_audio(audio, sr, name=sid, words=rel_words if rel_words else None)
            sn = snr_map.get(sid, {})
            rows.append({
                "video_id": vid,
                "video_title": vmeta.get("title", vid),
                "segment_id": sid,
                "audio_path": s["audio_path"],
                "duration_sec": float(s["duration_sec"]),
                "region_label": s.get("region_label"),
                "boundary_method": s.get("boundary_method"),
                "boundary_check": s.get("boundary_check"),
                "pause_ms": s.get("pause_ms"),
                "pause_depth_db": s.get("pause_depth_db"),
                "acoustic_depth_db": s.get("acoustic_depth_db"),
                "snr_wada_db": float(sn.get("snr_wada_db", np.nan)),
                "snr_segmental_db": float(sn.get("snr_segmental_db", np.nan)),
                "snr_noise_ref": sn.get("snr_noise_ref"),
                "cut_verdict": res["verdict"],
                "cut_risk": res["risk"],
                "start_risk": res["start_risk"],
                "end_risk": res["end_risk"],
                "speech_level_db": res["speech_level_db"],
                "noise_floor_db": res["noise_floor_db"],
                "contrast_db": res["contrast_db"],
                "flagged_sides": ",".join(res["flagged_sides"]),
                "used_whisper": res["used_whisper"],
                "reasons": "; ".join(res.get("reasons", [])),
            })

    df = pd.DataFrame(rows)
    df["is_seg_flag"] = df["boundary_check"] == "flagged_manual_review"
    df["is_cut_flag"] = df["cut_verdict"] == "FLAG"
    df["is_cut_rev"] = df["cut_verdict"] == "REVIEW"
    df["is_cut_any"] = df["cut_verdict"].isin(["FLAG", "REVIEW"])
    df["any_flag"] = df["is_seg_flag"] | df["is_cut_any"]

    wada_bins = [-100, 10, 20, 30, 40, 200]
    wada_labels = ["< 10 dB", "10–20 dB", "20–30 dB", "30–40 dB", ">= 40 dB"]
    df["wada_bin"] = pd.cut(df["snr_wada_db"], bins=wada_bins, labels=wada_labels)
    return df


def make_fig2_snr_bins(df: pd.DataFrame) -> None:
    """Fig 2: Flag rates and mean cut-risk across WADA-SNR bins."""
    grp = df.groupby("wada_bin", observed=False).agg(
        n=("segment_id", "count"),
        cut_flag_pct=("is_cut_flag", lambda x: x.mean() * 100),
        cut_any_pct=("is_cut_any", lambda x: x.mean() * 100),
        seg_flag_pct=("is_seg_flag", lambda x: x.mean() * 100),
        any_flag_pct=("any_flag", lambda x: x.mean() * 100),
        mean_risk=("cut_risk", "mean"),
        se_risk=("cut_risk", lambda x: x.dropna().std(ddof=1) / max(1, np.sqrt(x.dropna().count()))),
    ).reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = np.arange(len(grp))
    w = 0.26

    b1 = ax1.bar(x - w, grp["cut_flag_pct"], width=w, color=C_VERMILION, label="Cut-Checker FLAG", edgecolor="white", linewidth=0.5)
    b2 = ax1.bar(x, grp["cut_any_pct"], width=w, color=C_AMBER, label="Cut-Checker FLAG+REVIEW", edgecolor="white", linewidth=0.5)
    b3 = ax1.bar(x + w, grp["seg_flag_pct"], width=w, color=C_BLUE, label="Segmenter Manual-Review", edgecolor="white", linewidth=0.5)

    for i, row in grp.iterrows():
        top = max(row["cut_flag_pct"], row["cut_any_pct"], row["seg_flag_pct"])
        ax1.text(i, top + 2.5, f"n={int(row['n'])}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#222")

    ax1.set_xticks(x)
    ax1.set_xticklabels(grp["wada_bin"], rotation=15, ha="right")
    ax1.set_ylabel("Flagged Segments (%)")
    ax1.set_ylim(0, 92)
    ax1.set_title("(a) Flag Rate by WADA-SNR Regime")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel (b): Mean Cut-Risk + Combined Any-Flag rate
    ax2.errorbar(x, grp["mean_risk"], yerr=grp["se_risk"], fmt="o-", color=C_NAVY, lw=2.0, markersize=6, capsize=3.5, label="Mean Edge Cut-Risk (±SE)")
    ax2.axhline(0.35, color=C_AMBER, ls=":", lw=1.2, label="REVIEW threshold (0.35)")
    ax2.axhline(0.50, color=C_VERMILION, ls="--", lw=1.2, label="FLAG threshold (0.50)")
    for i, row in grp.iterrows():
        ax2.text(i, row["mean_risk"] + row["se_risk"] + 0.025, f"{row['mean_risk']:.2f}", ha="center", va="bottom", fontsize=7.8, color=C_NAVY)

    ax2.set_xticks(x)
    ax2.set_xticklabels(grp["wada_bin"], rotation=15, ha="right")
    ax2.set_ylabel("Mean Cut-Checker Edge Risk [0–1]")
    ax2.set_ylim(0, 0.62)
    ax2.set_title("(b) Mean Boundary Risk vs. WADA-SNR")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_snr_bin_flags.png")
    plt.close(fig)


def make_fig3_per_video(df: pd.DataFrame) -> None:
    """Fig 3: Per-recording WADA-SNR vs flag rates across the 7 real recordings."""
    v = df.groupby("video_id").agg(
        n=("segment_id", "count"),
        dur_min=("duration_sec", lambda x: x.sum() / 60.0),
        wada_med=("snr_wada_db", "median"),
        seg_snr_med=("snr_segmental_db", "median"),
        cut_any_pct=("is_cut_any", lambda x: x.mean() * 100),
        seg_flag_pct=("is_seg_flag", lambda x: x.mean() * 100),
        mean_risk=("cut_risk", "mean"),
    ).sort_values("wada_med").reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    y = np.arange(len(v))

    ax1.barh(y - 0.18, v["wada_med"], height=0.34, color=C_TEAL, label="Median WADA-SNR (dB)")
    ax1.barh(y + 0.18, v["seg_snr_med"], height=0.34, color=C_BLUE, alpha=0.8, label="Median Segmental-SNR (dB)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{r['video_id']}\n(n={int(r['n'])})" for _, r in v.iterrows()], fontsize=8)
    ax1.set_xlabel("Median Estimated SNR (dB)")
    ax1.set_xlim(-5, 118)
    ax1.set_title("(a) Recording Acoustic Quality")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=True, framealpha=0.92, fontsize=7.6)

    ax2.barh(y - 0.18, v["cut_any_pct"], height=0.34, color=C_VERMILION, label="Cut-Checker FLAG+REVIEW (%)")
    ax2.barh(y + 0.18, v["seg_flag_pct"], height=0.34, color=C_AMBER, label="Segmenter Manual-Review (%)")
    for i, r in v.iterrows():
        m = max(r["cut_any_pct"], r["seg_flag_pct"])
        ax2.text(m + 1.2, i, f"risk={r['mean_risk']:.2f}", va="center", fontsize=7.6, color="#333")
    ax2.set_xlabel("Flagged Segments (%)")
    ax2.set_xlim(0, 74)
    ax2.set_title("(b) Per-Recording Flag Rates")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=1, frameon=True, framealpha=0.92, fontsize=7.6)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_per_recording.png")
    plt.close(fig)


def make_fig4_snr_scatter(df: pd.DataFrame) -> None:
    """Fig 4: Dual-method SNR scatter stratified by cut-checker verdict & segmenter flag."""
    fig, ax = plt.subplots(figsize=(6.8, 3.3))

    ok = df[df["cut_verdict"] == "OK"]
    rev = df[df["cut_verdict"] == "REVIEW"]
    flg = df[df["cut_verdict"] == "FLAG"]

    ax.scatter(ok["snr_wada_db"], ok["snr_segmental_db"], s=22, alpha=0.55, color=C_TEAL, edgecolors="none", label=f"OK (n={len(ok)})")
    ax.scatter(rev["snr_wada_db"], rev["snr_segmental_db"], s=45, alpha=0.9, color=C_AMBER, edgecolors="#222", linewidths=0.6, marker="s", label=f"REVIEW (n={len(rev)})")
    ax.scatter(flg["snr_wada_db"], flg["snr_segmental_db"], s=58, alpha=0.95, color=C_VERMILION, edgecolors="#222", linewidths=0.7, marker="^", label=f"FLAG (n={len(flg)})")

    # Highlight segmenter-flagged clips with hollow ring
    sflg = df[df["is_seg_flag"]]
    ax.scatter(sflg["snr_wada_db"], sflg["snr_segmental_db"], s=110, facecolors="none", edgecolors=C_BLUE, linewidths=1.3, label=f"Segmenter Manual-Review (n={len(sflg)})")

    ax.axvline(10, color=C_VERMILION, ls="--", lw=1.0, alpha=0.7)
    ax.axvspan(-25, 10, color=C_VERMILION, alpha=0.07)
    ax.text(-23, 62, "Low WADA-SNR Zone\n(<10 dB: 75% FLAG/REV)", fontsize=7.8, color=C_VERMILION, va="top", fontweight="bold")

    ax.annotate("Noise-ref mismatch\n(5dqxJPnp-_4:\ndigital-zero silence ref)", xy=(0.15, 87.4), xytext=(17, 74),
                arrowprops=dict(arrowstyle="->", color="#444", lw=0.9), fontsize=7.6, color="#333",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#ccc", alpha=0.9))

    ax.set_xlabel("WADA-SNR (dB) [Blind Amplitude Distribution]")
    ax.set_ylabel("Segmental-SNR (dB) [Active Speech vs. Silence Ref]")
    ax.set_xlim(-25, 105)
    ax.set_ylim(10, 103)
    ax.set_title("Dual-Method SNR Stratification and Boundary Flag Distribution (N = 293)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.93, ncol=2, fontsize=7.6)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_snr_scatter.png")
    plt.close(fig)


def make_fig5_waveform_case_study() -> None:
    """Fig 5: Real waveform & 20 ms frame-energy edge comparison (Clean OK vs. Flagged Low-SNR)."""
    clean_wav = PROJECT_ROOT / "data/segments/0zQp3kS6B6w_seg_000002.wav"
    flag_wav = PROJECT_ROOT / "data/segments/wYe6E9Y8N-8_seg_000003.wav"

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 3.6), sharex=False)
    cases = [
        (clean_wav, "Clean High-SNR Segment (0zQp3kS6B6w_seg_000002)\nWADA=48.8 dB | Risk=0.00 | Verdict: OK", C_TEAL, 0),
        (flag_wav, "Low-SNR Flagged Segment (wYe6E9Y8N-8_seg_000003)\nWADA=9.9 dB | Risk=0.67 (start) | Verdict: FLAG", C_VERMILION, 1),
    ]

    for wav_path, title, col, row_idx in cases:
        audio, sr = sf.read(wav_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = audio - np.mean(audio)
        frame = int(round(FRAME_SEC * sr))
        energies = frame_energy_db(audio, frame)
        speech_db = float(np.percentile(energies, 75))
        noise_db = float(np.percentile(energies, 10))

        # Left column: Start 1.0 s waveform + 20 ms energy
        win_sec = 1.0
        n_samp = min(len(audio), int(win_sec * sr))
        t_samp = np.arange(n_samp) / sr
        n_frm = min(len(energies), int(win_sec / FRAME_SEC))
        t_frm = (np.arange(n_frm) + 0.5) * FRAME_SEC

        ax_w = axes[row_idx, 0]
        ax_w.plot(t_samp, audio[:n_samp], color=col, lw=0.6, alpha=0.85)
        ax_w.axvline(0.02, color="#222", ls="--", lw=0.9, label="20 ms edge window")
        ax_w.set_ylabel("Amplitude")
        ax_w.set_title(title if row_idx == 0 else title, fontsize=8.5, loc="left")
        if row_idx == 1:
            ax_w.set_xlabel("Time from Segment Start (s)")
        ax_w.set_ylim(-0.65, 0.65)

        ax_e = axes[row_idx, 1]
        ax_e.plot(t_frm, energies[:n_frm], "o-", color=col, lw=1.3, markersize=2.5, label="20 ms frame energy")
        ax_e.axhline(speech_db, color=C_NAVY, ls="--", lw=1.0, label=f"Speech 75th pct ({speech_db:.1f} dBFS)")
        ax_e.axhline(noise_db, color=C_GRAY, ls=":", lw=1.0, label=f"Noise 10th pct ({noise_db:.1f} dBFS)")
        ax_e.set_ylabel("Energy (dBFS)")
        ax_e.set_ylim(-68, -5)
        ax_e.set_title("Start Edge 20 ms Energy Trajectory (0–1.0 s)", fontsize=8.5)
        if row_idx == 1:
            ax_e.set_xlabel("Time from Segment Start (s)")
        ax_e.legend(loc="lower right", fontsize=6.8, frameon=True, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_waveform_case_study.png")
    plt.close(fig)


def make_fig6_boundary_methods(df: pd.DataFrame) -> None:
    """Fig 6: Boundary method breakdown — count, WADA-SNR, and flag rates."""
    m = df.groupby("boundary_method").agg(
        n=("segment_id", "count"),
        med_wada=("snr_wada_db", "median"),
        cut_any_pct=("is_cut_any", lambda x: x.mean() * 100),
        seg_flag_pct=("is_seg_flag", lambda x: x.mean() * 100),
        mean_risk=("cut_risk", "mean"),
    ).sort_values("n", ascending=True).reset_index()

    nice_names = {
        "energy_pause_v2": "energy_pause_v2",
        "whole_short_region": "whole_short_region",
        "whole_region_fit": "whole_region_fit",
        "whisper_word_timestamps_unverified_v1": "whisper_word_ts\n(unverified fallback)",
    }
    m["label"] = m["boundary_method"].map(lambda k: nice_names.get(k, k))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.5), sharey=True)
    y = np.arange(len(m))

    ax1.barh(y, m["n"], height=0.52, color=C_NAVY, alpha=0.88)
    for i, r in m.iterrows():
        ax1.text(r["n"] + 3, i, f"n={int(r['n'])} (med WADA={r['med_wada']:.1f} dB)", va="center", fontsize=7.6)
    ax1.set_yticks(y)
    ax1.set_yticklabels(m["label"], fontsize=8)
    ax1.set_xlabel("Segment Count")
    ax1.set_xlim(0, 290)
    ax1.set_title("(a) Volume & Median WADA-SNR by Method")

    ax2.barh(y - 0.16, m["cut_any_pct"], height=0.30, color=C_VERMILION, label="Cut-Checker FLAG+REVIEW (%)")
    ax2.barh(y + 0.16, m["seg_flag_pct"], height=0.30, color=C_BLUE, label="Segmenter Manual-Review (%)")
    for i, r in m.iterrows():
        top = max(r["cut_any_pct"], r["seg_flag_pct"])
        ax2.text(top + 1.5, i, f"risk={r['mean_risk']:.2f}", va="center", fontsize=7.6)
    ax2.set_xlabel("Flagged Segments (%)")
    ax2.set_xlim(0, 128)
    ax2.set_title("(b) Flag Rate by Segmentation Method")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.4)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_boundary_methods.png")
    plt.close(fig)


def main() -> None:
    df = load_real_dataset()
    df.to_csv(DOC_DIR / "segmentation_snr_audit_293.csv", index=False)

    make_fig2_snr_bins(df)
    make_fig3_per_video(df)
    make_fig4_snr_scatter(df)
    make_fig5_waveform_case_study()
    make_fig6_boundary_methods(df)

    # Save exact summary JSON for verified reporting
    summary = {
        "total_segments": int(len(df)),
        "total_recordings": int(df["video_id"].nunique()),
        "total_duration_min": round(float(df["duration_sec"].sum() / 60.0), 2),
        "cut_verdict_counts": df["cut_verdict"].value_counts().to_dict(),
        "boundary_check_counts": df["boundary_check"].value_counts().to_dict(),
        "any_flag_count": int(df["any_flag"].sum()),
        "any_flag_pct": round(float(df["any_flag"].mean() * 100), 2),
    }
    with open(DOC_DIR / "report_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Generated all figures and data summaries in:", DOC_DIR)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
