# Understanding the Speech-to-Text Corpus Project

This guide follows the code that runs today. It explains the pipeline from an input recording to reviewed transcripts, then walks through segmentation, the three optional ASR integrations, Gemma's MSA and summary tools, and speaker diarization. The snippets are shortened to spotlight the important decisions; the linked source files are the authority if implementation details change.

## 1. A mental model of the project

The project is a corpus-preparation and review system, not just a speech recognizer. It takes an audio or video source, prepares a standard audio file, finds useful speech regions, cuts them into traceable clips, optionally runs several recognizers, compares their results, and leaves final transcript decisions to a human reviewer.

```text
URL or local media
  -> ingest/extract audio and write source metadata
  -> visualize audio
  -> classify 50 ms frames into speech / silence / music / mixed regions
  -> obtain Whisper word timestamps
  -> cut speech/mixed regions at safe boundaries and export WAV clips
  -> optional SNR measurement
  -> ASR engines write separate candidate transcripts
  -> normalize and compare candidates; assign review/triage state
  -> human reviews and saves final transcript
  -> optional Gemma MSA rewrite, Arabic summary, and speaker tools
```

The main orchestrator is [`src/pipeline.py`](src/pipeline.py). The Streamlit user interface is [`app_pipeline_dashboard.py`](app_pipeline_dashboard.py). The processing modules are under [`src/`](src/). For one recording ID, expect related files such as:

- `metadata/<id>.json`: source and processed-audio facts.
- `data/processed/<id>_regions.json`: classified time ranges.
- `metadata/<id>_segments.json` and `data/segments/<id>_seg_*.wav`: clip manifest and clip audio.
- `metadata/<id>_transcripts.json`: ASR candidates and evaluation fields.
- `metadata/<id>_review.csv`: review decisions, final transcript, and optional MSA fields.
- `metadata/<id>_diarization.json`: whole-recording speaker turns when enabled.
- `metadata/<id>_review_summary.json`: summary when explicitly generated in Review.

The pipeline does not automatically decide which model is correct. Candidate transcripts remain separate (`asr_a_text`, `asr_b_text`, etc.); the review CSV's `final_transcript` is the human-edited/selected text.

## 2. How current segmentation works

### 2.1 First it finds candidate speech regions

`classify_audio()` in [`src/classifier.py`](src/classifier.py) requires a 16 kHz WAV, converts stereo to mono, computes 50 ms frame energy and spectral flatness, and runs Silero voice activity detection. The project combines these signals into frame labels, then merges adjacent labels into regions. Segmentation only consumes regions labeled `speech` or `mixed`; it does not cut music or silence into transcript clips.

### 2.2 It asks Whisper where the words are

Before making clips, `run_pipeline()` loads Whisper and calls `get_word_timestamps_for_regions()`. These timestamps are alignment evidence: they help segmentation reject a candidate cut if that time falls inside a word. They are not the final ASR pass and they do not provide a guarantee that every boundary is perfect. If Whisper timestamp extraction fails, the pipeline logs the failure and segmentation can continue with acoustic pause evidence alone.

### 2.3 It chooses each next cut

`export_segments()` passes each speech/mixed region to `segment_speech_region()`. The defaults are 5–15 seconds, with a preferred inner target window; the dashboard can pass different minimum and maximum values. Short natural regions stay whole, and a region that fits under the maximum stays one clip.

For a longer region, `find_cut_point_details()` repeatedly searches forward from the current segment start:

1. Measure 20 ms frame energies over the audio this next clip could cover.
2. Estimate this local passage's speech loudness using its 75th-percentile frame level. A frame at least 15 dB below that estimate counts as quiet.
3. Group quiet frames into runs; a run must last at least 150 ms to count as a pause. This filters many tiny closures inside words.
4. Search the middle of the requested duration range first, then widen the search toward its edges.
5. Add Whisper word gaps in range. Reject pause cuts that Whisper says lie inside a timed word.
6. Score the remaining candidates using pause depth/quality, alignment confidence, and closeness to the target duration.
7. Choose the highest-scoring candidate.

The logic in simplified form:

```python
speech_db = estimate_local_speech_level(audio, current_start)
threshold = speech_db - 15.0
pauses = quiet_runs(frame_energy(audio), below=threshold, min_duration=0.15)

candidates = pauses_in_duration_window(pauses)
candidates += whisper_word_gaps_in_duration_window(word_timestamps)
candidates = [c for c in candidates if not splits_a_timed_word(c)]

if candidates:
    cut = max(candidates, key=score_pause_alignment_and_target_distance)
elif strict_word_boundaries:
    cut = region_end       # keep remainder together; mark for human review
else:
    cut = smoothed_low_energy_fallback()
```

That fallback policy matters: pipeline uses `strict_word_boundaries=True`. If there is no accepted pause or timed word gap for a safe cut, it keeps the remaining region as one potentially overlong clip and marks the boundary `flagged_manual_review`. It does not knowingly make an unverified cut just to meet the duration target. Compatibility/non-strict mode can use a low-energy fallback, but flags it.

### 2.4 Padding and exported metadata

The region's outer beginning/end gets up to 0.15 seconds of padding. At an internal pause, padding is capped at 40% of that pause, and cannot exceed 0.15 seconds. This prevents the padding from reaching into neighboring words when a pause is short. Adjacent segments share the same internal boundary/padding so they do not create inconsistent gaps.

Each segment manifest record carries its time range, duration, source region label/confidence, `boundary_method` (`energy_pause_v2`), `boundary_check`, duration preferences, and measurements such as pause length/depth and cut energy. A human can therefore see which cuts were automatically supported and which need review. “Auto verified” means the algorithm found its configured acoustic pause evidence (or no internal cut was needed); it is not a human guarantee of perfect word alignment.

Key implementation: [`src/segmenter.py`](src/segmenter.py), called by Stage 5 in [`src/pipeline.py`](src/pipeline.py). The corresponding test file is [`tests/test_segmenter.py`](tests/test_segmenter.py).

## 3. Jais, Gemini, and Gemma ASR: what is configured and how it runs

These are optional comparison recognizers. The standard Stage 7 pair is Whisper (Engine A) and Cohere (Engine B); Jais, Gemini, and Gemma audio ASR add candidate outputs. They do not silently overwrite the final reviewed transcript.

### Jais-ASR: local HTTP service

Jais is the Egyptian Arabic (`EG`) recognizer. The application does not load its model in the dashboard process. It sends each clip as WAV to a local, OpenAI-compatible endpoint supplied by the IFM patched `llama.cpp` server. The base URL defaults to `http://127.0.0.1:8080` and can be changed with `JAIS_ASR_BASE_URL`. A health check to `/health` controls whether the dashboard enables it. The request posts the file and language to `/v1/audio/transcriptions`; the response is saved into Engine F fields. A leading `[EG]` marker is stripped because it is a language tag, not speech.

```python
base_url = os.getenv("JAIS_ASR_BASE_URL", "http://127.0.0.1:8080").rstrip("/")
response = requests.post(
    f"{base_url}/v1/audio/transcriptions",
    files={"file": (wav_path.name, wav_file, "audio/wav")},
    data={"language": "EG"},
)
record.update({"asr_f_text": transcript, "asr_f_engine": "jais-asr-gguf-local"})
```

Setup needs the IFM-compatible fork, its required Jais patch, a built `llama-server`, and the model GGUF plus audio encoder (mmproj). This is why a stock llama.cpp executable is not assumed compatible. See [`CLOUD_ASR_SETUP.md`](CLOUD_ASR_SETUP.md) for the exact setup commands and hardware notes. The app-side readiness and request code are in [`src/transcriber.py`](src/transcriber.py).

### Gemini: remote API

Gemini sends selected segment audio to Google's API. Readiness requires both `GEMINI_API_KEY` and the optional `google-genai` dependency. The model defaults to `gemini-3.5-transcribe`, configurable with `GEMINI_ASR_MODEL`. The code uploads the clip, requests verbatim transcription, adds `ar-EG` or `en-US` when the selected language is Arabic or English, reads the response text, then tries to delete the temporary uploaded file. The candidate is saved under Engine D fields. Network/API failure is handled so completed local candidates can still proceed through the later pipeline stages.

```python
uploaded = client.files.upload(file=wav_path)
response = client.interactions.create(
    model=GEMINI_ASR_MODEL,
    input=[{"type": "audio", "uri": uploaded.uri, "mime_type": "audio/wav"}],
    generation_config={"transcription_config": {"mode": {"type": "verbatim"}}},
)
transcript = response.output_text
```

The request timeout, transient-error retry policy, and optional dependencies are documented in [`CLOUD_ASR_SETUP.md`](CLOUD_ASR_SETUP.md). Audio leaves the computer for this comparison, unlike local Jais.

### Gemma audio transcription: local llama.cpp CLI

Gemma audio ASR runs the `google/gemma-4-E2B-it-qat-q4_0-gguf` model through a local `llama-cli` executable. It uses llama.cpp's audio input (`--audio`), not Ollama. The audio clip is limited to 30 seconds. The prompt asks for a plain transcription in the selected language (or the original language in auto mode), and stdout is cleaned of CLI decorations before the result is saved under Engine C fields. Set `LLAMA_CLI_PATH` or put `llama-cli` on PATH; `GEMMA4_GGUF_MODEL` can select another compatible Hugging Face GGUF identifier.

```python
command = [
    llama_cli, "-hf", GEMMA_HF_MODEL,
    "--audio", str(wav_path), "-p", prompt,
    "-n", "256", "--single-turn", "--simple-io",
]
completed = subprocess.run(command, capture_output=True, timeout=600, check=True)
```

This is a distinct Gemma deployment from the text assistant in the next section. For installation/configuration pointers see the optional ASR setup document and [`src/transcriber.py`](src/transcriber.py).

### How the comparison is saved and used

The pipeline runs local comparisons and optional Gemini over the same exported clip WAVs. The limit is controlled by `transcription_limit` and `cloud_asr_limit`. Each engine writes its own fields to `metadata/<id>_transcripts.json`; downstream normalization/evaluation compares candidates. In Review, the reviewer can listen, compare outputs, and select/edit a final transcript. Candidate generation is not the approval step.

## 4. Gemma MSA mapping and Arabic summarization

### This Gemma is a different service

The review-only text functions in [`src/arabic_assistant.py`](src/arabic_assistant.py) call a local Ollama server at `http://127.0.0.1:11434`. The default text model is `gemma4:e2b`. `GEMMA_OLLAMA_MODEL`, `GEMMA_OLLAMA_URL`, and `GEMMA_OLLAMA_NUM_CTX` can override the model, address, and context size. The application checks Ollama's `/api/tags` to confirm the model has already been pulled, then calls `/api/generate` with a deterministic temperature of zero, a bounded token count/context, and a five-minute model keep-alive. It does not download/load an ASR model through this code.

### MSA mapping: one reviewed transcript at a time

The Review page filters for clips with a saved final transcript and a human `accepted` or `corrected` decision. When the reviewer presses “Generate MSA equivalent,” it sends that final transcript to a prompt asking Gemma to preserve meaning, names, and numbers, and return only the MSA rewrite. The suggestion and model ID are stored in the review CSV columns `gemma_msa_text` and `gemma_msa_model`; they are displayed/exportable separately from the original final transcript. If the final transcript is edited later, the previous mapping is cleared so it cannot be mistaken for a mapping of the new text.

```python
if review_status in ("accepted", "corrected") and human_reviewed_by:
    msa = rewrite_to_msa(model, final_transcript)
    save_msa_mapping(video_id, segment_id, msa, model_id)
```

This is a suggestion, not a replacement of the reviewed transcript, and the code does not use it as the summary input.

### Summary: only saved, accepted/corrected human transcript text

The summary button gathers accepted/corrected final transcripts that have a human reviewer. It does not summarize raw ASR hypotheses, pending rows, rejected rows, or MSA fields. `summarize_reviewed_transcripts()` summarizes groups of eight transcripts first; if there are several group summaries, it repeatedly summarizes groups of up to four summaries until one remains. This map/reduce shape limits how much source text is sent in one generation while still producing a recording-level summary.

```python
for chunk in chunks(transcripts, size=8):
    partials.append(summarize_text(join_segment_ids_and_text(chunk)))
while len(partials) > 1:
    partials = [summarize_text(join(group)) for group in chunks(partials, size=4)]
```

The saved JSON includes the model, generation timestamp, exact source transcript snapshot, and summary. On later visits the page compares the snapshot with current reviewed transcripts and warns when the source has changed; the reviewer can refresh the summary. MSA and summary are independent user-triggered actions and do not run as part of ASR pipeline stages. See [`app_pipeline_dashboard.py`](app_pipeline_dashboard.py), [`src/arabic_assistant.py`](src/arabic_assistant.py), and MSA persistence logic in [`src/review_store.py`](src/review_store.py).

## 5. How speech diarization works

“Diarization” answers “who spoke when?” It does not identify a speaker's real-world name. This project uses the optional `pyannote/speaker-diarization-community-1` pipeline to find timestamped turns, labeled with anonymous IDs such as `SPEAKER_00`.

The architecture deliberately runs diarization in a separate Python process. `src/diarizer.py` resolves `DIARIZATION_PYTHON` (or the current interpreter), starts `src/diarization_worker.py`, passes the processed WAV and Hugging Face token, then reads the worker's JSON result. This lets diarization use a dedicated environment (`requirements-diarization.txt`) without forcing pyannote/Torch dependency versions into the main ASR environment. The worker averages stereo channels to mono, loads the pyannote pipeline, selects CUDA when requested/available (otherwise CPU), and returns sorted absolute start/end times and speaker IDs. The user must accept the model's Hugging Face conditions and set `HF_TOKEN` (or `HUGGINGFACE_TOKEN`).

The pipeline diarizes the whole processed recording, saves `metadata/<id>_diarization.json`, then intersects each whole-recording turn with each exported clip. Turns with less than 50 ms overlap are ignored. Each clip-relative turn stores both absolute and in-clip timestamps, speaker ID, and a text slot. Whisper then transcribes each turn crop (with a small 0.12 s cushion) so Review can show text aligned to the speaker turn. Those turns are saved to the segment manifest and mirrored into the transcript JSON.

```python
start = max(segment_start, turn_start)
end = min(segment_end, turn_end)
if end - start >= 0.05:
    clip_turn = {
        "start_sec": start,
        "end_sec": end,
        "start_in_clip_sec": start - segment_start,
        "end_in_clip_sec": end - segment_start,
        "speaker_id": speaker_id,
    }
```

Diarization is opt-in in pipeline settings. Speaker IDs are local to a diarization run; `SPEAKER_00` is not a permanent identity across recordings and does not mean a particular person. The separate [`src/speaker_id.py`](src/speaker_id.py) tool optionally creates voice embeddings for enrolled speakers and can suggest identity matches; that is an additional speaker-identification feature, not what the diarizer itself does. See also [`requirements-diarization.txt`](requirements-diarization.txt).

## 6. A walkthrough you can give someone else

> “We ingest a source recording and standardize it into a processed WAV. We classify short audio frames to isolate speech and mixed regions, then use both local acoustic pauses and Whisper's word timestamps to choose safe clip boundaries. Each clip keeps timestamps and boundary confidence in a manifest. We run speech recognizers as independent candidates—Whisper and Cohere by default, with optional local Jais, local Gemma audio, and cloud Gemini. We normalize and compare their results, but a human reviewer decides the final transcript. After review, a separate local Gemma text model can suggest an MSA rewrite or summarize only accepted/corrected final transcripts. Optional pyannote diarization labels who spoke when, and Whisper can transcribe each turn.”

A few useful distinctions to remember:

- **Segmentation is not transcription.** It decides which audio spans become clips; Whisper word times are boundary clues.
- **Diarization is not speaker naming.** It assigns anonymous turn labels; optional voice enrollment is separate.
- **ASR candidates are not final text.** Human review owns the final transcript.
- **There are two Gemma paths.** Gemma 4 audio ASR uses llama.cpp; review MSA/summary uses Ollama text generation.
- **Jais is local; Gemini is remote.** They have different privacy, setup, and failure characteristics.
- **MSA mapping and summary are post-review helpers.** Neither changes the ASR candidate set or automatically replaces the final transcript.

## 7. Where to read next

1. Start with [`src/pipeline.py`](src/pipeline.py) `run_pipeline()` to see the stage order.
2. Read [`src/classifier.py`](src/classifier.py) and [`src/segmenter.py`](src/segmenter.py) for regions and clip boundaries.
3. Read [`src/transcriber.py`](src/transcriber.py) for model adapters and transcript fields.
4. Read [`src/normalizer.py`](src/normalizer.py), [`src/evaluator.py`](src/evaluator.py), and [`src/review_store.py`](src/review_store.py) for comparison, triage, and human decisions.
5. Read [`src/diarizer.py`](src/diarizer.py) plus [`src/diarization_worker.py`](src/diarization_worker.py) for speaker turns.
6. Read [`src/arabic_assistant.py`](src/arabic_assistant.py) and the review sections in [`app_pipeline_dashboard.py`](app_pipeline_dashboard.py) for MSA and summary actions.
7. Use [`Readme.md`](Readme.md) and [`CLOUD_ASR_SETUP.md`](CLOUD_ASR_SETUP.md) for operator setup instructions.
