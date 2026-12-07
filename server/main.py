"""FastAPI app: streaming WebSocket, batch upload endpoint and static UI."""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Header, HTTPException, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.staticfiles import StaticFiles

from . import protocol
from .audio import StreamingResampler, decode_pcm, load_audio_file
from .config import Settings
from .engine import EnginePair, build_pair
from .streaming import StreamingSession

settings = Settings.from_env()

# One decode at a time, process-wide: MLX/MPS/CTranslate2 models are not
# thread-safe and a second concurrent decode would only steal CPU from the
# first. Sessions queue naturally instead of thrashing.
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")
_engines: EnginePair | None = None
_engine_lock = threading.Lock()
_ready = threading.Event()


def get_engines() -> EnginePair:
    global _engines
    if _engines is None:
        with _engine_lock:
            if _engines is None:
                _engines = build_pair(settings)
    return _engines


def _warmup() -> None:
    try:
        get_engines().warmup()
        print(f"ASR ready: engine={settings.engine} models={settings.models()}", flush=True)
    except Exception as exc:  # pragma: no cover - startup must survive a bad model
        print(f"ASR warmup failed: {exc}")
    finally:
        _ready.set()


async def _ensure_ready(timeout: float = 120.0) -> None:
    """First decode must not race the warmup thread (MLX is not thread-safe)."""
    if _ready.is_set():
        return
    await run_in_threadpool(_ready.wait, timeout)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Warm up on the same single-thread executor that will serve decodes:
    # MLX compiles per thread, and a warmup on another thread would leave the
    # first real decode paying the compile cost again.
    _executor.submit(_warmup)
    yield


app = FastAPI(title="Live Whisper", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_active_sessions = 0


# ---------------------------------------------------------------------------
# health
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict:
    partial, final = settings.models()
    return {
        "status": "ok",
        "protocol": protocol.PROTOCOL_VERSION,
        "engine": settings.engine,
        "models": {"partial": partial, "final": final},
        "device": settings.resolved_device(),
        "sessions": _active_sessions,
        "settings": settings.describe(),
    }


# ---------------------------------------------------------------------------
# batch upload (kept from the PoC, now on the shared engine)
# ---------------------------------------------------------------------------
_MIME_EXTENSIONS = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/webm": "webm",
    "audio/ogg": "ogg",
    "audio/mpeg": "mp3",
    "audio/mp4": "m4a",
    "audio/flac": "flac",
}


def _extension(mime: str | None, filename: str | None) -> str:
    normalized = (mime or "").split(";", 1)[0].strip().lower()
    if normalized in _MIME_EXTENSIONS:
        return _MIME_EXTENSIONS[normalized]
    if filename and "." in filename:
        return filename.rsplit(".", 1)[1].lower()
    return "webm"


@app.post("/transcribe")
def http_transcribe(file: UploadFile, x_audio_type: str = Header(None)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No selected file")
    _ready.wait(120.0)
    suffix = "." + _extension(x_audio_type, file.filename)
    with tempfile.NamedTemporaryFile(delete=True, suffix=suffix) as temp_audio:
        shutil.copyfileobj(file.file, temp_audio)
        temp_audio.flush()
        try:
            audio = load_audio_file(temp_audio.name, settings.sample_rate)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    engine = get_engines().final
    result = engine.transcribe(audio, language=settings.language if settings.language != "auto" else None, mode="final")
    return {
        "message": "Success",
        "transcription": result.text,
        "duration": round(result.decode_ms / 1000.0, 3),
        "audio_duration": round(len(audio) / settings.sample_rate, 3),
        "language": result.language,
        "words": [word.as_dict() for word in result.words],
    }


# ---------------------------------------------------------------------------
# streaming websocket
# ---------------------------------------------------------------------------
def _put(outbox: asyncio.Queue, message: dict) -> None:
    """Enqueue without ever blocking the decode loop; stale partials are droppable."""
    if outbox.full():
        if message.get("type") == "partial":
            return
        try:
            outbox.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        outbox.put_nowait(message)
    except asyncio.QueueFull:
        pass


async def _sender(websocket: WebSocket, outbox: asyncio.Queue) -> None:
    try:
        while True:
            message = await outbox.get()
            if message is None:
                return
            await websocket.send_json(message)
    except Exception:
        return


async def _worker(
    session: StreamingSession,
    outbox: asyncio.Queue,
    wake: asyncio.Event,
) -> None:
    loop = asyncio.get_running_loop()
    while True:
        job = session.next_job()
        if job is None:
            if session.closed:
                break
            wake.clear()
            if session.next_job() is not None:  # avoid a lost wake-up
                continue
            try:
                await asyncio.wait_for(wake.wait(), timeout=0.5)
            except (asyncio.TimeoutError, TimeoutError):
                pass
            continue
        try:
            result, detection = await loop.run_in_executor(_executor, session.run, job)
        except Exception as exc:  # a broken decode must not kill the session
            print(f"decode failed ({job.kind} seg {job.seg}): {exc}")
            for message in session.apply(job, None, None):
                _put(outbox, message)
            _put(outbox, protocol.error("decode_failed", str(exc)[:300]))
            continue
        for message in session.apply(job, result, detection):
            _put(outbox, message)
    for message in session._drain():
        _put(outbox, message)
    _put(outbox, protocol.done(session.summary()))
    _put(outbox, None)


async def _receive_start(websocket: WebSocket) -> protocol.StartMessage | None:
    try:
        message = await asyncio.wait_for(websocket.receive(), timeout=30.0)
    except Exception:
        return None
    if message.get("type") == "websocket.disconnect":
        return None
    text = message.get("text")
    if text is None:
        await websocket.send_json(protocol.error("no_start", "the first frame must be a start message"))
        return None
    if protocol.looks_like_legacy_mime(text):
        await websocket.send_json(
            protocol.error(
                "legacy_protocol",
                "The v1 protocol (MIME type + container chunks) is gone. Send a JSON "
                'start message and raw 16 kHz PCM: {"type":"start","language":"auto"}',
            )
        )
        return None
    try:
        parsed = protocol.parse_client_message(text)
    except ValueError as exc:
        await websocket.send_json(protocol.error("bad_request", str(exc)))
        return None
    if not isinstance(parsed, protocol.StartMessage):
        await websocket.send_json(protocol.error("bad_request", "expected a start message"))
        return None
    if parsed.sample_rate < 8000 or parsed.sample_rate > 96000:
        await websocket.send_json(protocol.error("bad_request", "unsupported sample_rate"))
        return None
    return parsed


@app.websocket("/ws")
@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket) -> None:
    global _active_sessions
    await websocket.accept()
    if _active_sessions >= settings.max_sessions:
        await websocket.send_json(
            protocol.error("busy", f"{settings.max_sessions} sessions already active")
        )
        await websocket.close(code=1013)
        return

    start = await _receive_start(websocket)
    if start is None:
        await websocket.close(code=1002)
        return

    await _ensure_ready()
    try:
        engines = get_engines()
    except Exception as exc:
        await websocket.send_json(protocol.error("engine_unavailable", str(exc)[:300]))
        await websocket.close(code=1011)
        return

    session = StreamingSession(
        settings,
        engines,
        language=start.language,
        keyterms=start.keyterms,
        keyterm_boost=start.keyterm_boost,
        sample_rate=start.sample_rate,
        partial_interval_ms=start.partial_interval_ms,
        min_silence_ms=start.min_silence_ms,
    )
    resampler = (
        StreamingResampler(start.sample_rate, session.sample_rate)
        if start.sample_rate != session.sample_rate
        else None
    )

    _active_sessions += 1
    outbox: asyncio.Queue = asyncio.Queue(maxsize=256)
    wake = asyncio.Event()
    sender = asyncio.create_task(_sender(websocket, outbox))
    worker = asyncio.create_task(_worker(session, outbox, wake))

    await outbox.put(
        protocol.ready(
            engine=settings.engine,
            model=engines.label,
            device=settings.resolved_device(),
            sample_rate=session.sample_rate,
            language=session.lang.describe(),
            settings={
                "partial_interval_ms": round(session.partial_interval * 1000 / session.sample_rate),
                "min_silence_ms": round(session.min_silence * 1000 / session.sample_rate),
                "keyterms": session.boost.keyterms,
                "keyterm_boost": session.boost.enabled,
                "vad": settings.vad,
            },
        )
    )

    stopping = False
    try:
        while not stopping:
            try:
                message = await websocket.receive()
            except Exception:
                break
            if message.get("type") == "websocket.disconnect":
                break

            text = message.get("text")
            if text is not None:
                try:
                    command = protocol.parse_client_message(text)
                except ValueError as exc:
                    await outbox.put(protocol.error("bad_request", str(exc)))
                    continue
                if isinstance(command, protocol.ConfigMessage):
                    if command.keyterms is not None:
                        session.set_keyterms(command.keyterms, command.keyterm_boost)
                    if command.keyterm_boost is not None and command.keyterms is None:
                        session.set_keyterms(session.boost.keyterms, command.keyterm_boost)
                    if command.partial_interval_ms:
                        session.partial_interval = int(
                            session.sample_rate * command.partial_interval_ms / 1000
                        )
                    if command.min_silence_ms:
                        session.min_silence = int(
                            session.sample_rate * command.min_silence_ms / 1000
                        )
                    if command.language and command.language != session.lang.requested:
                        session.set_language(command.language)
                        await outbox.put(
                            protocol.language_event(
                                session.lang.state.value,
                                session.lang.language,
                                session.lang.prob,
                                changed=True,
                            )
                        )
                    wake.set()
                elif isinstance(command, protocol.FlushMessage):
                    for event in session.request_flush():
                        _put(outbox, event)
                    wake.set()
                elif isinstance(command, protocol.StopMessage):
                    for event in session.finish():
                        _put(outbox, event)
                    wake.set()
                    stopping = True
                continue

            chunk = message.get("bytes")
            if not chunk:
                continue
            try:
                samples = decode_pcm(chunk, start.format)
            except ValueError as exc:
                _put(outbox, protocol.error("bad_audio", str(exc)))
                continue
            if resampler is not None:
                samples = resampler.process(samples)
            for event in session.push_audio(samples):
                _put(outbox, event)
            wake.set()

        # Let the decoder flush pending finals and revisions.
        try:
            await asyncio.wait_for(worker, timeout=30.0)
        except (asyncio.TimeoutError, TimeoutError):
            worker.cancel()
        except Exception:
            pass
        try:
            await asyncio.wait_for(sender, timeout=10.0)
        except (asyncio.TimeoutError, TimeoutError):
            sender.cancel()
        try:
            await websocket.close()
        except Exception:
            pass
    finally:
        _active_sessions = max(0, _active_sessions - 1)
        for task in (worker, sender):
            if not task.done():
                task.cancel()


static_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), settings.static_dir)
if os.path.isdir(static_dir):
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="ui")
