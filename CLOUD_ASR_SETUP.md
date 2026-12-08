# Optional Gemini and Jais-ASR comparison

The pipeline can optionally add Gemini and Jais-ASR transcripts alongside
Whisper, Cohere, and Gemma. Gemini sends selected audio to Google's API.
Jais-ASR runs locally through a Jais-compatible llama.cpp server, so it does
not need an API key or send audio to a cloud transcription provider.

## Install the app-side dependencies

From the project directory, using the same Python environment as Streamlit:

```powershell
python -m pip install -r requirements-cloud-asr.txt
```

## Configure Gemini (optional)

Create a Gemini API key in Google AI Studio. For persistent local setup, copy
`.env.example` to `.env` in the project root, then replace the placeholder with
your key:

```dotenv
GEMINI_API_KEY=your-google-ai-studio-key
```

The app loads this file when it starts. `.env` is ignored by Git, so the key
stays local. Install the optional dependencies once with
`python -m pip install -r requirements-cloud-asr.txt`. Gemini ASR uses Google's
dedicated `gemini-3.5-transcribe` model through the Interactions API (`v1beta`),
with verbatim mode and an Egyptian Arabic language hint when Arabic is selected.
This model has a free tier, subject to Google's current account and usage limits.

## Set up the local Jais-ASR server

Jais-ASR is open-weight and supports Egyptian Arabic (`EG`). Its GGUF release
requires IFM's patched llama.cpp fork; the standard llama.cpp/llama.exe build
does not support its architecture. The Windows build needs Git, CMake, and
Visual Studio C++ build tools. The commands below make a CPU build; CUDA is
optional and requires a compatible CUDA toolkit and GPU build setup. They
follow the [official Jais-ASR-GGUF instructions](https://huggingface.co/IFM/Jais-ASR-GGUF).

Install the Hugging Face CLI, then clone and patch IFM's llama.cpp fork:

```powershell
python -m pip install -U huggingface_hub
git clone --branch model/K2Horizon https://github.com/MBZUAI-IFM/llama.cpp.git .\llama.cpp-jais
hf download IFM/Jais-ASR-GGUF llama.cpp-jais-asr.patch --local-dir .\llama.cpp-jais
Set-Location .\llama.cpp-jais
git checkout 35999d101cf2233fc54f09c3c8d599da7303ce02
git apply .\llama.cpp-jais-asr.patch
cmake -B build -DGGML_CUDA=OFF
cmake --build build --config Release --target llama-server
```

In a separate PowerShell window, download the Q4_K_M model and its audio
encoder (the model card's 4-bit Medium configuration):

```powershell
hf download IFM/Jais-ASR-GGUF Jais-ASR-Q4_K_M.gguf mmproj-Jais-ASR-Q6_K.gguf --local-dir .\jais-asr-model
```

For the quantized Q4_K_M model, the model card lists about 3.71 GB combined
model files and about 5.03 GiB peak GPU memory. The CPU build avoids a CUDA
toolkit requirement but can be slower. CUDA acceleration requires a compatible
CUDA-enabled build of the IFM fork; the standard llama installer is not enough
by itself.

After building the IFM fork and downloading the model and audio encoder files,
start its server from the folder containing the files. For example, when the
fork's server executable is available:

```powershell
& "C:\path\to\llama.cpp-jais\build\bin\Release\llama-server.exe" `
  -m .\jais-asr-model\Jais-ASR-Q4_K_M.gguf `
  --mmproj .\jais-asr-model\mmproj-Jais-ASR-Q6_K.gguf `
  --port 8080
```

The app checks `http://127.0.0.1:8080/health` and posts WAV files to
`/v1/audio/transcriptions`, setting the language to Egyptian Arabic (`EG`).
If you run the server on another host or port, set `JAIS_ASR_BASE_URL` before
starting Streamlit, for example:

```powershell
$env:JAIS_ASR_BASE_URL = "http://127.0.0.1:8080"
```

## Start the app

Gemini is enabled when its key and Python package are available. Jais-ASR is
enabled when the local server responds to its health check. After creating or
editing `.env`, restart Streamlit so it loads the updated values:

```powershell
$env:JAIS_ASR_BASE_URL = "http://127.0.0.1:8080"
streamlit run app_pipeline_dashboard.py
```

The Pipeline page runs local comparisons (Jais-ASR and Gemma 4) before the
optional Gemini comparison, capped at 20 segments per model by default. Gemini
requests have a two-minute timeout and retry transient server errors once. If a
segment still fails, Gemini records the failure and moves on to the next one;
the pipeline then continues to normalization and triage.
The Review page has per-segment transcription buttons.
Gemini and Jais-ASR outputs are saved separately in the transcript JSON and
review CSV; they do not replace the final transcript automatically. Existing
Azure outputs remain in their legacy fields for older recordings.

## References

- [Jais-ASR model card](https://huggingface.co/IFM/Jais-ASR)
- [Jais-ASR GGUF, quantizations, and llama.cpp instructions](https://huggingface.co/IFM/Jais-ASR-GGUF)
- [Gemini audio input](https://ai.google.dev/gemini-api/docs/audio)
