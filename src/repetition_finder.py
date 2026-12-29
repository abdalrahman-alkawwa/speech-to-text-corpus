"""
src/repetition_finder.py
========================
Find hesitation sounds, elongations and self-repeats in ASR transcripts, per
segment, across several ASR engines.

Categories
----------
hesitation      thinking / humming sounds            ممممم   اااااه   امممم
laughter        laughter written out                 ههههه   هاهاها
elongation      a real word with a stretched letter  بفكررر   طيييب   بفكـــر
word_repeat     the same word repeated               بفكر بفكر   لا لا لا
phrase_repeat   the same 2-3 word phrase repeated    انا رايح انا رايح
partial_repeat  a stutter: fragment, then the word   بف بفكر   (min fragment len 2)

Words are compared after normalisation (diacritics/tatweel removed, alef/yaa/taa
marbuta folded, stretched letters collapsed), so "بفكررر بفكر" is also a
word_repeat of "بفكر" - and the elongation is reported separately.

Several engines
---------------
Every engine's transcript of a segment is analysed on its own. A finding counts
if ANY engine produced it ("even if only one model picked it"). To avoid
double-counting the same event seen by several engines, the segment count for a
(category, pattern) is the MAX count over engines, and the finding also records
which engines saw it. This is a lower bound when engines disagree about where
the repeats are, but never counts one event twice.

IMPORTANT: feed this RAW per-engine transcripts. Normalisers (and Whisper itself)
often delete exactly the things this module looks for.

Only the standard library is used, so this module imports instantly and is
safe to use from Streamlit, a CLI or a test.
"""

from __future__ import annotations

import csv
import html
import io
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

CATEGORIES = ("hesitation", "laughter", "elongation",
              "word_repeat", "phrase_repeat", "partial_repeat")
DETECTOR_VERSION = "v2"

CATEGORY_LABELS = {
    "hesitation": "Hesitation sound (ممم، اااه)",
    "laughter": "Laughter (ههههه)",
    "elongation": "Elongated word (بفكررر)",
    "word_repeat": "Repeated word (بفكر بفكر)",
    "phrase_repeat": "Repeated phrase (انا رايح انا رايح)",
    "partial_repeat": "Stutter / partial repeat (بف بفكر)",
}
CATEGORY_SHORT = {
    "hesitation": "Hesitation", "laughter": "Laughter", "elongation": "Elongation",
    "word_repeat": "Word repeat", "phrase_repeat": "Phrase repeat",
    "partial_repeat": "Stutter",
}
CATEGORY_COLOURS = {  # translucent so they work in light and dark themes
    "hesitation": "rgba(255, 193, 7, 0.45)",
    "laughter": "rgba(233, 30, 99, 0.35)",
    "elongation": "rgba(33, 150, 243, 0.40)",
    "word_repeat": "rgba(76, 175, 80, 0.40)",
    "phrase_repeat": "rgba(0, 188, 212, 0.40)",
    "partial_repeat": "rgba(156, 39, 176, 0.35)",
}

DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u06D6-\u06ED]")
TATWEEL = "\u0640"
TOKEN_RE = re.compile(r"[\w\u0640\u064B-\u0652\u0670]+", re.UNICODE)
ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
                       "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})

# (applied to the folded token)
_LAUGH = re.compile(r"^(?:ه{3,}|(?:ها){2,}ه?)$")
_HESITATION = [
    re.compile(r"^ا{2,}$"),                 # ااااا
    re.compile(r"^(?:ا{2,}ه+|ا+ه{2,})ا*$"), # ااه  اااااه  اههه (not single "اه" / "اها" = yes)
    re.compile(r"^[اه]*م{2,}$"),            # مم  ممممم  امممم  همم
    re.compile(r"^ا+و{2,}ه?$"),             # اووو
    re.compile(r"^ا+ي{3,}$"),               # ايييي (not "اي" / "ايه" / "ايي")
]
HES_KEY_HUM = "مم…"
HES_KEY_AH = "اه…"

# Short function words that are legitimate prefixes of other words: "ال الكتاب"
# or "في فيه" are not stutters. Used only by partial_repeat.
PARTIAL_STOP = frozenset({
    "ال", "في", "من", "ما", "لا", "يا", "لو", "لي", "له", "به", "ان", "ام", "او",
    "اه", "اها", "مع", "عن", "علي", "الي", "ده", "دي", "ايه", "هو", "هي", "كل", "قد",
})


@dataclass(frozen=True)
class DetectorSettings:
    elongation_min: int = 3          # same letter this many times in a row = stretched
    max_gap: int = 0                 # allow this many other words between repeats
    max_phrase_len: int = 3          # longest repeated phrase (words)
    detect_laughter: bool = True
    detect_partial: bool = True
    fragment_min_len: int = 2        # shortest stutter fragment (letters)
    extra_fillers: Tuple[str, ...] = ()   # extra exact filler words, e.g. ("يعني",)


DEFAULT_SETTINGS = DetectorSettings()


# --------------------------------------------------------------------------- #
# Tokens + normalisation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Tok:
    raw: str
    start: int
    end: int


def tokenize(text: str) -> List[Tok]:
    return [Tok(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text or "")]


def fold(token: str) -> str:
    """Comparison form: no diacritics/tatweel, folded letter variants, lower-case."""
    t = DIACRITICS.sub("", token).replace(TATWEEL, "")
    return t.translate(_FOLD).lower()


def collapse(token: str, min_run: int) -> str:
    """Collapse runs of the same character of length >= min_run to one character."""
    if min_run < 2:
        return token
    return re.sub(r"(.)\1{%d,}" % (min_run - 1), r"\1", token)


def is_elongated(raw: str, min_run: int) -> bool:
    t = DIACRITICS.sub("", raw)
    if any(ch.isdigit() for ch in t):
        return False
    letters = max((len(list(g)) for k, g in groupby(t) if k != TATWEEL), default=0)
    tatweel = max((len(list(g)) for k, g in groupby(t) if k == TATWEEL), default=0)
    return letters >= min_run or tatweel >= 2


@lru_cache(maxsize=64)
def _extra_set(cfg: DetectorSettings) -> frozenset:
    return frozenset(fold(w) for w in cfg.extra_fillers if w.strip())


def _hesitation_key(folded: str, cfg: DetectorSettings) -> Optional[str]:
    if folded in _extra_set(cfg):
        return folded
    if any(p.match(folded) for p in _HESITATION):
        return HES_KEY_HUM if "م" in folded else HES_KEY_AH
    return None


# --------------------------------------------------------------------------- #
# Detection (one transcript)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Finding:
    category: str
    key: str                     # normalised pattern (what findings are grouped by)
    surface: str                 # as written in the transcript
    span: Tuple[int, int]        # character span in the transcript
    reps: int = 1                # run length for repeats (2 = said twice)


def detect(text: str, cfg: DetectorSettings = DEFAULT_SETTINGS) -> List[Finding]:
    """All findings in one transcript, sorted by position."""
    text = text or ""
    findings: List[Finding] = []
    content: List[Tuple[str, Tok]] = []     # tokens eligible for repeat detection

    for tok in tokenize(text):
        f = fold(tok.raw)
        if not f:
            continue
        if _LAUGH.match(f):
            if cfg.detect_laughter:
                findings.append(Finding("laughter", "ههه…", tok.raw, (tok.start, tok.end)))
            continue
        hkey = _hesitation_key(f, cfg)
        if hkey is not None:
            findings.append(Finding("hesitation", hkey, tok.raw, (tok.start, tok.end)))
            continue
        key = collapse(f, cfg.elongation_min)
        if is_elongated(tok.raw, cfg.elongation_min):
            findings.append(Finding("elongation", key, tok.raw, (tok.start, tok.end)))
        content.append((key, tok))

    findings.extend(_repeat_findings(content, text, cfg))
    return sorted(findings, key=lambda x: (x.span[0], x.span[1]))


def _repeat_findings(content: List[Tuple[str, Tok]], text: str,
                     cfg: DetectorSettings) -> List[Finding]:
    keys = [k for k, _ in content]
    toks = [t for _, t in content]
    n = len(keys)
    used = [False] * n
    out: List[Finding] = []

    def span(a: int, b: int) -> Tuple[int, int]:
        return toks[a].start, toks[b].end

    # 1) repeated phrases (longest first), adjacent
    for size in range(min(cfg.max_phrase_len, n // 2), 1, -1):
        i = 0
        while i + 2 * size <= n:
            block = keys[i:i + size]
            if (len(set(block)) > 1 and block == keys[i + size:i + 2 * size]
                    and not any(used[i:i + 2 * size])):
                reps, j = 2, i + 2 * size
                while j + size <= n and keys[j:j + size] == block and not any(used[j:j + size]):
                    reps += 1
                    j += size
                for k in range(i, j):
                    used[k] = True
                s = span(i, j - 1)
                out.append(Finding("phrase_repeat", " ".join(block), text[s[0]:s[1]], s, reps))
                i = j
            else:
                i += 1

    # 2) repeated words (optionally with up to max_gap words in between)
    for i in range(n):
        if used[i]:
            continue
        idxs, last = [i], i
        while True:
            nxt = None
            for g in range(cfg.max_gap + 1):
                k = last + 1 + g
                if k >= n:
                    break
                if not used[k] and keys[k] == keys[i]:
                    nxt = k
                    break
            if nxt is None:
                break
            idxs.append(nxt)
            last = nxt
        if len(idxs) >= 2:
            for k in idxs:
                used[k] = True
            s = span(i, last)
            out.append(Finding("word_repeat", keys[i], text[s[0]:s[1]], s, len(idxs)))

    # 3) stutters: a fragment immediately followed by a word that starts with it
    if cfg.detect_partial:
        for i in range(n - 1):
            a, b = keys[i], keys[i + 1]
            if (not used[i] and len(a) >= cfg.fragment_min_len and len(b) > len(a)
                    and b.startswith(a) and a not in PARTIAL_STOP):
                used[i] = True
                s = span(i, i + 1)
                out.append(Finding("partial_repeat", b, text[s[0]:s[1]], s, 2))
    return out


# --------------------------------------------------------------------------- #
# Merging engines, segments, totals
# --------------------------------------------------------------------------- #
@dataclass
class MergedFinding:
    category: str
    key: str
    count: int                                   # max over engines
    engines: Dict[str, int] = field(default_factory=dict)       # engine -> its own count
    surfaces: Dict[str, List[str]] = field(default_factory=dict)  # engine -> as written


def merge_findings(by_engine: Dict[str, List[Finding]]) -> List[MergedFinding]:
    buckets: Dict[Tuple[str, str], MergedFinding] = {}
    for eng, fs in by_engine.items():
        counts = Counter((f.category, f.key) for f in fs)
        for (cat, key), n in counts.items():
            m = buckets.setdefault((cat, key), MergedFinding(cat, key, 0))
            m.engines[eng] = n
            m.count = max(m.count, n)
            m.surfaces[eng] = [f.surface for f in fs if (f.category, f.key) == (cat, key)]
    order = {c: i for i, c in enumerate(CATEGORIES)}
    return sorted(buckets.values(), key=lambda m: (order[m.category], -m.count, m.key))


@dataclass
class SegmentReport:
    seg_id: str
    index: int
    source: str
    start: Optional[float]
    end: Optional[float]
    texts: Dict[str, str]                       # engine -> transcript
    findings_by_engine: Dict[str, List[Finding]]
    merged: List[MergedFinding]
    audio_path: Optional[str] = None

    def filtered(self, cats: Optional[Iterable[str]] = None,
                 min_engines: int = 1) -> List[MergedFinding]:
        keep = None if cats is None else set(cats)
        return [m for m in self.merged
                if (keep is None or m.category in keep) and len(m.engines) >= min_engines]

    def counts(self, cats: Optional[Iterable[str]] = None,
               min_engines: int = 1) -> Dict[str, int]:
        c: Dict[str, int] = {k: 0 for k in CATEGORIES}
        for m in self.filtered(cats, min_engines):
            c[m.category] += m.count
        return c


def analyse_texts(texts: Dict[str, str], cfg: DetectorSettings = DEFAULT_SETTINGS
                  ) -> Tuple[Dict[str, List[Finding]], List[MergedFinding]]:
    by_engine = {eng: detect(t, cfg) for eng, t in texts.items()}
    return by_engine, merge_findings(by_engine)


def effective_categories(
    source: str,
    cats: Optional[Iterable[str]] = None,
    drop_by_source: Optional[Dict[str, Iterable[str]]] = None,
) -> List[str]:
    """Return active categories for `source` in canonical order."""
    keep = None if cats is None else set(cats)
    dropped = set(drop_by_source.get(source, ())) if drop_by_source else set()
    return [c for c in CATEGORIES if (keep is None or c in keep) and c not in dropped]


def active_categories(
    reports: Sequence[SegmentReport],
    cats: Optional[Iterable[str]] = None,
    drop_by_source: Optional[Dict[str, Iterable[str]]] = None,
) -> List[str]:
    """Return categories kept for at least one report (or `cats` if reports is empty)."""
    keep = None if cats is None else set(cats)
    base = [c for c in CATEGORIES if keep is None or c in keep]
    if not reports or not drop_by_source:
        return base
    present = {c for r in reports for c in effective_categories(r.source, base, drop_by_source)}
    return [c for c in base if c in present]


def summarise(reports: Sequence[SegmentReport], cats: Optional[Iterable[str]] = None,
              min_engines: int = 1,
              drop_by_source: Optional[Dict[str, Iterable[str]]] = None) -> Dict[str, Any]:
    cat_list = active_categories(reports, cats, drop_by_source)
    by_cat = {c: {"instances": 0, "segments": 0, "single_engine": 0} for c in cat_list}
    engines = sorted({e for r in reports for e in r.texts})
    by_engine = {e: 0 for e in engines}
    seg_with = total = 0
    for r in reports:
        eff = effective_categories(r.source, cats, drop_by_source)
        ms = r.filtered(eff, min_engines)
        if ms:
            seg_with += 1
        seen = set()
        for m in ms:
            d = by_cat[m.category]
            d["instances"] += m.count
            total += m.count
            if m.category not in seen:
                d["segments"] += 1
                seen.add(m.category)
            if len(m.engines) == 1:
                d["single_engine"] += m.count
            for e, n in m.engines.items():
                by_engine[e] += n
    return {"n_segments": len(reports), "segments_with_findings": seg_with,
            "instances": total, "by_category": by_cat, "by_engine": by_engine,
            "engines": engines}


# --------------------------------------------------------------------------- #
# Loading segments (JSON / JSONL / CSV / TXT) and picking fields
# --------------------------------------------------------------------------- #
def parse_upload(name: str, data: bytes) -> List[Dict[str, Any]]:
    """Return a list of segment dicts from an uploaded .json / .jsonl / .csv / .txt file."""
    text = data.decode("utf-8-sig")
    lower = name.lower()
    if lower.endswith(".txt"):
        segs = [{"segment_id": Path(name).stem, "transcript": text.strip()}]
    elif lower.endswith(".csv"):
        segs = [dict(r) for r in csv.DictReader(io.StringIO(text))]
    else:
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            obj = [json.loads(line) for line in text.splitlines() if line.strip()]
        segs = _segments_from_json(obj)
    for s in segs:
        s["__source__"] = name
    return segs


def _segments_from_json(obj: Any) -> List[Dict[str, Any]]:
    def dicts(v):
        return [dict(x) for x in v if isinstance(x, dict)]

    if isinstance(obj, list):
        return dicts(obj)
    if isinstance(obj, dict):
        for key in ("segments", "clips", "results", "items", "data", "transcripts"):
            v = obj.get(key)
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return dicts(v)
        lists = [v for v in obj.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
        if lists:
            return dicts(max(lists, key=len))
        if obj and all(isinstance(v, dict) for v in obj.values()):
            return [{"_key": k, **v} for k, v in obj.items()]
    raise ValueError("Could not find a list of segments in this file")


def flatten(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        if str(k).startswith("__"):
            continue
        path = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, path + "."))
        else:
            out[path] = v
    return out


def string_fields(segments: Sequence[Dict[str, Any]], sample: int = 300) -> List[str]:
    """Every field path that holds a string in at least one of the first `sample` segments."""
    seen: Dict[str, int] = {}
    for seg in segments[:sample]:
        for p, v in flatten(seg).items():
            if isinstance(v, str):
                seen[p] = seen.get(p, 0) + 1
    return [p for p, _ in sorted(seen.items(), key=lambda kv: -kv[1])]


_NOT_TEXT = re.compile(r"(^|\.)(.*path|.*file|.*url|.*link|id|.*_id|.*name|source)$", re.I)
_NOT_RAW_TEXT = re.compile(
    r"(^|\.)(.*_norm|.*_eval_text|vote_text|gemma_msa_text|final_transcript)$",
    re.I,
)


def guess_text_fields(segments: Sequence[Dict[str, Any]], sample: int = 300) -> List[str]:
    """Fields that look like raw transcripts: mostly Arabic text, not ids/paths/normalized."""
    sampled = segments[:sample]
    if not sampled:
        return []
    arabic: Counter = Counter()
    for seg in sampled:
        for p, v in flatten(seg).items():
            if isinstance(v, str) and ARABIC_RE.search(v):
                arabic[p] += 1
    out = [p for p, n in arabic.most_common()
           if n >= 0.2 * len(sampled)
           and not _NOT_TEXT.search(p)
           and not _NOT_RAW_TEXT.search(p)]
    return out


def pick_field(paths: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lowered = {p: p.split(".")[-1].lower() for p in paths}
    for cand in candidates:
        for p, last in lowered.items():
            if last == cand:
                return p
    return None


ID_CANDIDATES = ("source_file", "original_file", "original_name", "segment_id", "clip_id", "id", "clip", "clip_name", "segment", "index", "_key", "name")
START_CANDIDATES = ("start_sec", "start", "start_time", "begin", "t0")
END_CANDIDATES = ("end_sec", "end", "end_time", "stop", "t1")
AUDIO_CANDIDATES = ("audio_path", "audio_file", "clip_path", "path", "file", "wav", "audio")


def engine_labels(paths: Sequence[str]) -> Dict[str, str]:
    last = {p: p.split(".")[-1] for p in paths}
    dupes = {v for v in last.values() if list(last.values()).count(v) > 1}
    return {p: (p if last[p] in dupes else last[p]) for p in paths}


def _num(v: Any) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def analyse_all(
    segments: Sequence[Dict[str, Any]],
    text_fields: Sequence[str],
    id_field: Optional[str] = None,
    start_field: Optional[str] = None,
    end_field: Optional[str] = None,
    audio_field: Optional[str] = None,
    cfg: DetectorSettings = DEFAULT_SETTINGS,
) -> List[SegmentReport]:
    labels = engine_labels(text_fields)
    reports: List[SegmentReport] = []
    for i, seg in enumerate(segments):
        flat = flatten(seg)
        texts = {labels[p]: flat[p] for p in text_fields
                 if isinstance(flat.get(p), str) and flat[p].strip()}
        by_engine, merged = analyse_texts(texts, cfg)
        raw_id = flat.get(id_field) if id_field else None
        if raw_id in (None, "") and id_field != "segment_id":
            raw_id = flat.get("segment_id")
        audio = flat.get(audio_field) if audio_field else None
        reports.append(SegmentReport(
            seg_id=str(raw_id) if raw_id not in (None, "") else str(i + 1),
            index=i, source=str(seg.get("__source__", "")),
            start=_num(flat.get(start_field)) if start_field else None,
            end=_num(flat.get(end_field)) if end_field else None,
            texts=texts, findings_by_engine=by_engine, merged=merged,
            audio_path=str(audio) if audio else None))
    return reports


# --------------------------------------------------------------------------- #
# Display + export helpers
# --------------------------------------------------------------------------- #
def highlight_html(text: str, findings: Iterable[Finding], rtl: bool = True) -> str:
    """Escape `text` and wrap the matched spans in coloured <mark> tags."""
    labels: List[Optional[str]] = [None] * len(text)
    findings = list(findings)
    # repeats first, so the more specific sound/elongation marks win where they overlap
    for cat in ("word_repeat", "phrase_repeat", "partial_repeat",
                "elongation", "hesitation", "laughter"):
        for f in findings:
            if f.category == cat:
                for i in range(f.span[0], min(f.span[1], len(text))):
                    labels[i] = cat
    parts: List[str] = []
    i = 0
    while i < len(text):
        j = i
        while j < len(text) and labels[j] == labels[i]:
            j += 1
        chunk = html.escape(text[i:j]).replace("\n", "<br>")
        if labels[i]:
            parts.append(
                f'<mark title="{html.escape(CATEGORY_LABELS[labels[i]])}" '
                f'style="background:{CATEGORY_COLOURS[labels[i]]};color:inherit;'
                f'padding:1px 3px;border-radius:4px">{chunk}</mark>')
        else:
            parts.append(chunk)
        i = j
    body = "".join(parts)
    if not rtl:
        return body
    return f'<div dir="rtl" style="font-size:1.15rem;line-height:2.1">{body}</div>'


def found_by(m: MergedFinding) -> str:
    return ", ".join(f"{e} ×{n}" for e, n in m.engines.items())


def written_as(m: MergedFinding, limit: int = 4) -> str:
    seen: List[str] = []
    for fs in m.surfaces.values():
        for s in fs:
            if s not in seen:
                seen.append(s)
    extra = f" (+{len(seen) - limit})" if len(seen) > limit else ""
    return " | ".join(seen[:limit]) + extra


def findings_csv_bytes(reports: Sequence[SegmentReport], cats: Optional[Iterable[str]] = None,
                       min_engines: int = 1,
                       drop_by_source: Optional[Dict[str, Iterable[str]]] = None) -> bytes:
    buf = io.StringIO(newline="")
    w = csv.writer(buf)
    w.writerow(["segment", "source", "start_sec", "end_sec", "category", "pattern",
                "count", "engines_found", "n_engines", "found_by", "written_as"])
    for r in reports:
        eff = effective_categories(r.source, cats, drop_by_source)
        for m in r.filtered(eff, min_engines):
            w.writerow([r.seg_id, r.source, r.start, r.end, m.category, m.key, m.count,
                        ";".join(m.engines), len(m.engines), found_by(m), written_as(m, 10)])
    return buf.getvalue().encode("utf-8-sig")


def segments_csv_bytes(reports: Sequence[SegmentReport], cats: Optional[Iterable[str]] = None,
                       min_engines: int = 1,
                       drop_by_source: Optional[Dict[str, Iterable[str]]] = None) -> bytes:
    cat_list = active_categories(reports, cats, drop_by_source)
    buf = io.StringIO(newline="")
    w = csv.writer(buf)
    w.writerow(["segment", "source", "start_sec", "end_sec", *cat_list, "total"])
    for r in reports:
        eff = effective_categories(r.source, cats, drop_by_source)
        c = r.counts(eff, min_engines)
        w.writerow([r.seg_id, r.source, r.start, r.end, *(c[k] for k in cat_list),
                    sum(c[k] for k in cat_list)])
    return buf.getvalue().encode("utf-8-sig")


def report_json_bytes(reports: Sequence[SegmentReport], cats: Optional[Iterable[str]] = None,
                      min_engines: int = 1,
                      drop_by_source: Optional[Dict[str, Iterable[str]]] = None) -> bytes:
    cat_list = active_categories(reports, cats, drop_by_source)
    segments_json = []
    for r in reports:
        eff = effective_categories(r.source, cats, drop_by_source)
        c = r.counts(eff, min_engines)
        segments_json.append({
            "segment": r.seg_id, "source": r.source, "start_sec": r.start, "end_sec": r.end,
            "counts": {k: c[k] for k in cat_list},
            "findings": [{"category": m.category, "pattern": m.key, "count": m.count,
                          "engines": m.engines, "written_as": m.surfaces}
                         for m in r.filtered(eff, min_engines)],
        })
    data = {
        "summary": summarise(reports, cats, min_engines, drop_by_source=drop_by_source),
        "segments": segments_json,
    }
    return json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
