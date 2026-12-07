# Live Whisper

Streaming speech-to-text over a WebSocket: raw 16 kHz PCM in, volatile words in
a few hundred milliseconds, committed text as the sentence stabilises, and a
background revision pass that repairs what was already shown.

Built on Whisper with [MLX](https://github.com/ml-explore/mlx) on Apple Silicon
(`whisper-large-v3-turbo`), with `faster-whisper` (CTranslate2) and
`openai-whisper` behind the same `AsrEngine` interface. The browser UI is plain
HTML/CSS/JS — no build step — and the server is FastAPI.

```
 microphone
    │  AudioWorklet, 16 kHz, PCM s16le
    ▼
┌──────────────┐   start / config / flush / stop
│  WebSocket   │◀───────────────────────────────┐
│  /ws/stream  │                                │
└──────┬───────┘                                │
       │ binary PCM frames                      │
       ▼                                        │
┌──────────────┐   Silero VAD (ONNX)            │
│  RingBuffer  │──► 32 ms frames ──► segments   │
└──────┬───────┘                                │
       │                                        │
       ▼                                        │
┌──────────────────────────────────────────────┴───┐
│ StreamingSession                                  │
│  · partial jobs every 500 ms  → LocalAgreement-2  │
│  · final job when the speaker pauses              │
│  · revision job on the previous segment            │
└──────┬────────────────────────────────────────────┘
       │  partial / final / revision / vad / stats
       ▼
   browser: solid committed words, dimmed volatile tail,
   changed words flash amber when a revision lands
```

## Why it feels fast

- **Partial vs committed text.** A cheap model (`whisper-small`) decodes the
  current window every 500 ms. Only words that two consecutive hypotheses agree
  on are promoted to *committed*; the rest stay dimmed. A commit never moves
  backwards, so the solid prefix is stable while you speak.
- **Finals with the big model.** When VAD detects a pause, the segment is
  re-decoded with `whisper-large-v3-turbo` and replaces the volatile tail
  atomically.
- **Smart replay.** Once the next segment exists and the speaker pauses, the
  previous segment is re-decoded with a couple of seconds of following audio as
  context, then patched in place (`revision`). A word-level LCS in the client
  highlights exactly what changed. Revisions are opportunistic: they only run
  while no segment is open, at most every 8 s, and are skipped when decoding is
  already using most of the real-time budget or when the user presses stop.
- **Bounded decoding.** `sample_len` is derived from the audio duration, so the
  decoder cannot spend Whisper's 224-token budget repeating itself on a short
  fragment. The mel still uses the model's 30 s context (truncating the encoder
  was measured to cause repetition loops).
- **No word-alignment tax on partials.** DTW word alignment is a second decoder
  pass. Partials interpolate word times between the first and last timestamp
  token instead; only revisions pay for exact alignment.

## Requirements

- Python **3.13** (3.14/3.15 currently lack wheels for `onnxruntime`/`torch`)
- `ffmpeg` on the PATH (audio files are decoded with it)
- macOS 14+ on Apple Silicon for the MLX engine; Linux/CPU works with
  `faster-whisper`
- First run downloads the models from Hugging Face (~2 GB for small + turbo)

## Setup

```sh
git clone <this repo> && cd PoC-OpenAI-Whisper

# uv is the fastest way to get a 3.13 interpreter with wheels
uv venv --python 3.13
uv pip install --python .venv/bin/python -r requirements.txt
```

Plain `venv` works too:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional engines:

```sh
# reference implementation (pulls torch)
pip install openai-whisper
# or, on Linux, faster-whisper is already in requirements.txt
```

## Run

```sh
source .venv/bin/activate
uvicorn app:app --host 127.0.0.1 --port 5000
```

Open <http://127.0.0.1:5000>. Press **Start** (or <kbd>⌘/Ctrl</kbd> +
<kbd>⇧</kbd> + <kbd>Space</kbd>) and speak. The model warms up in a background
thread at startup; the first WebSocket decode waits for it, so the first words
do not pay the MLX compile cost.

Environment overrides use the `WG_` prefix:

| Variable | Default | Meaning |
| --- | --- | --- |
| `WG_ENGINE` | `mlx` | `mlx`, `mlx-q4`, `faster`, `whisper`, `mock` |
| `WG_PARTIAL_MODEL` | `mlx-community/whisper-small-mlx` | fast partial model |
| `WG_FINAL_MODEL` | `mlx-community/whisper-large-v3-turbo` | final/revision model |
| `WG_LANGUAGE` | `auto` | `auto`, `fr`, `en`, … |
| `WG_VAD` | `silero` | `silero`, `energy`, `off` |
| `WG_VAD_THRESHOLD` | `0.5` | Silero speech probability |
| `WG_PARTIAL_INTERVAL_MS` | `500` | cadence of partial decodes |
| `WG_PARTIAL_WINDOW_S` | `12` | max partial decode window |
| `WG_MIN_SILENCE_MS` | `400` | pause that closes a segment |
| `WG_MAX_SEGMENT_MS` | `20000` | soft cut for continuous speech |
| `WG_PREROLL_MS` | `200` | audio kept before speech onset |
| `WG_MIN_SPEECH_MS` | `250` | shorter blips are discarded |
| `WG_KEYTERM_BOOST` | `true` | vocabulary prompting + spelling repair |
| `WG_KEYTERM_MIN_SIMILARITY` | `0.82` | fuzzy keyterm replacement threshold |
| `WG_REVISION_MAX_AGE_MS` | `15000` | how long a segment may be revised |
| `WG_REVISION_MIN_WORD_CHANGE` | `0.08` | minimum diff to emit a revision |
| `WG_REVISION_BUDGET_RTF` | `0.75` | above this decode/stream ratio, skip revisions |
| `WG_REVISION_MIN_INTERVAL_S` | `8` | minimum spacing between revision decodes |
| `WG_MAX_SESSIONS` | `2` | concurrent WebSockets (extra clients get `busy`) |
| `WG_STATIC_DIR` | `static` | UI directory served at `/` |

All `Settings` fields are overridable this way; see `server/config.py`.

## WebSocket protocol (v2)

Connect to `/ws/stream` (`/ws` is kept as an alias for older clients). The first
text frame must be JSON:

```json
{"type":"start","language":"auto","sample_rate":16000,"format":"pcm_s16le",
 "keyterms":["Kubernetes","Gemma"],"keyterm_boost":true}
```

After that, send **binary** frames of raw little-endian PCM (mono). Frames are
usually 100 ms; the server resamples anything that is not 16 kHz. The following
JSON text commands are accepted at any time:

```json
{"type":"config","language":"fr","keyterms":["MLX"],"partial_interval_ms":400}
{"type":"flush"}
{"type":"stop"}
```

Server events:

| Type | Shape |
| --- | --- |
| `ready` | `engine`, `model`, `device`, `sample_rate`, `language`, `settings` |
| `vad` | `speech`, `level` |
| `language` | `state` (`unknown`/`candidate`/`locked`), `lang`, `prob`, `seg`, `changed` |
| `partial` | `seg`, `rev`, `lang`, `text`, `stable`, `words[]`, `duration` |
| `final` | same as `partial`, plus `avg_logprob` |
| `revision` | `seg`, `rev`, `reason` (`context`/`keyterm`/`language`), `text`, `words[]` |
| `stats` | `rtf`, `decode_ms`, `audio_ms`, `partials`, `revisions`, `language` |
| `error` | `code`, `message` |
| `done` | `finals`, `segments`, `revisions`, `first_partial_ms`, `rtf`, `text`, `language` |

`stable` is the number of leading words that may be rendered solid; the rest is
the volatile tail. All word times are seconds since the start of the stream.

The old v1 protocol (bare MIME type + container chunks) is rejected with
`{"type":"error","code":"legacy_protocol"}`.

## HTTP endpoint

The original upload path is still available:

```sh
curl -X POST http://127.0.0.1:5000/transcribe \
  -H "X-Audio-Type: audio/wav" \
  -F "file=@sample/audio.wav"
```

`GET /api/health` reports the engine, models, device and active session count.

## Tools

```sh
# replay a file through the real streaming state machine (offline tuning)
python tools/replay.py sample/audio.wav --speed 0 --print-partials
python tools/replay.py sample/audio.wav --engine faster --language fr --speed 1

# drive a running server with the same protocol as the browser
python tools/ws_client.py sample/audio.wav --url ws://127.0.0.1:5000/ws/stream --speed 1

# phase-0 engine/window benchmark
python tools/bench_engines.py

# mock-engine smoke test (no model download)
python tools/smoke.py
```

`replay.py` prints the transcript, WER (when a sibling `.txt` exists), first
partial latency, final latency p50 and the real-time factor. On this M4 with
`sample/audio.wav` (12.7 s, French), driven live at 1× over the WebSocket: WER
0.000, first partial ≈ 1.2 s, final p50 ≈ 1.4 s, RTF ≈ 0.55–0.75 depending on
whether a revision runs.

## Tests

```sh
pytest -q
```

The suite uses the mock engine and an always-speech VAD, so it runs in under a
second with no model downloads. It covers the ring buffer/resampler, Silero and
energy VAD, LocalAgreement commit monotonicity, revisions, language locking,
keyterm repair, the wire protocol and the WebSocket lifecycle.

## Layout

```
server/
  main.py        FastAPI app, WebSocket worker/sender, HTTP upload, static UI
  streaming.py   VAD segmentation, LocalAgreement-2, finals, revisions
  config.py      Settings + WG_* env overrides
  audio.py       PCM decode, resampler, ring buffer
  vad.py         Silero (ONNX) / energy / off
  language.py    per-session auto-detection and locking
  keyterm.py     vocabulary prompting + spelling repair
  filters.py     hallucination, repetition and empty-text guards
  protocol.py    pydantic client messages + server event builders
  engine/        AsrEngine interface + mlx / faster / whisper / mock
static/          browser client (AudioWorklet, transcript renderer)
tools/           replay, ws client, benchmarks, smoke test
tests/           pytest suite
```

## Known limitations

- One decode at a time per process (`ThreadPoolExecutor(max_workers=1)`).
  Concurrent sessions queue; beyond 2 clients the server answers `busy`.
- A revision is triggered only while no segment is open and a following segment
  exists, so rapid back-and-forth speech may not leave enough of a pause for it.
  Single short utterances are never revised.
- Word times on partials and finals are interpolated between timestamp tokens,
  not DTW-aligned. Revisions use exact alignment. SRT export is therefore
  segment-accurate rather than word-accurate for unrevised segments.
- Streaming quality is bounded by Whisper's 30 s windows and by the partial
  model; `whisper-small` makes mistakes that the turbo final usually repairs.
