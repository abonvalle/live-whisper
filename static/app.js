/* Live transcription client: microphone -> 16 kHz PCM -> WebSocket. */
(function () {
  const $ = (id) => document.getElementById(id);

  const ui = {
    record: $("recordButton"),
    stop: $("stopButton"),
    status: $("status"),
    statusText: $("statusText"),
    meter: $("meterFill"),
    language: $("languageSelect"),
    device: $("deviceSelect"),
    settingsToggle: $("settingsToggle"),
    settings: $("settings"),
    keyterms: $("keytermsInput"),
    echoCancel: $("echoCancel"),
    noiseSuppress: $("noiseSuppress"),
    autoGain: $("autoGain"),
    copy: $("copyButton"),
    txt: $("txtButton"),
    srt: $("srtButton"),
    clear: $("clearButton"),
    metrics: $("metrics"),
    debugToggle: $("debugToggle"),
    debug: $("debug"),
    dbgEngine: $("dbgEngine"),
    dbgModel: $("dbgModel"),
    dbgLang: $("dbgLang"),
    dbgRtf: $("dbgRtf"),
    dbgDecode: $("dbgDecode"),
    dbgPartials: $("dbgPartials"),
    dbgRevisions: $("dbgRevisions"),
    dbgBuffer: $("dbgBuffer"),
    debugLog: $("debugLog"),
    toast: $("toast"),
  };

  const session = {
    ws: null,
    context: null,
    stream: null,
    node: null,
    sink: null,
    source: null,
    recording: false,
    stopping: false,
    sampleRate: 16000,
    sentSamples: 0,
    startedAt: 0,
    dropped: 0,
    stats: null,
    ready: null,
  };

  const view = new TranscriptView($("transcript"), {
    empty: $("emptyState"),
    jump: $("jumpLive"),
  });

  // ---------------------------------------------------------------- helpers
  function wsURL() {
    if (location.protocol === "file:") return "ws://127.0.0.1:5000/ws/stream";
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    return `${scheme}://${location.host}/ws/stream`;
  }

  function setStatus(state, text) {
    ui.status.dataset.state = state;
    ui.statusText.textContent = text;
  }

  let toastTimer = null;
  function toast(message) {
    ui.toast.textContent = message;
    ui.toast.hidden = false;
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => {
      ui.toast.hidden = true;
    }, 5000);
  }

  function logDebug(line) {
    if (ui.debug.hidden) return;
    const stamp = new Date().toLocaleTimeString();
    ui.debugLog.textContent = `${stamp} ${line}\n${ui.debugLog.textContent}`.slice(0, 4000);
  }

  function keytermList() {
    return ui.keyterms.value
      .split(",")
      .map((term) => term.trim())
      .filter(Boolean);
  }

  function setRecordingUI(recording) {
    ui.record.hidden = recording;
    ui.stop.hidden = !recording;
    ui.record.disabled = recording;
  }

  // ------------------------------------------------------------- microphone
  async function listDevices() {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const inputs = devices.filter((device) => device.kind === "audioinput");
      const current = ui.device.value;
      ui.device.innerHTML = '<option value="">Default</option>';
      inputs.forEach((device, index) => {
        const option = document.createElement("option");
        option.value = device.deviceId;
        option.textContent = device.label || `Microphone ${index + 1}`;
        ui.device.appendChild(option);
      });
      if (current) ui.device.value = current;
    } catch (error) {
      /* enumeration needs permission on some browsers; it will fill in after start */
    }
  }

  function micConstraints() {
    const constraints = {
      echoCancellation: ui.echoCancel.checked,
      noiseSuppression: ui.noiseSuppress.checked,
      autoGainControl: ui.autoGain.checked,
    };
    if (ui.device.value) constraints.deviceId = { exact: ui.device.value };
    return { audio: constraints };
  }

  async function startCapture() {
    session.stream = await navigator.mediaDevices.getUserMedia(micConstraints());
    session.context = new AudioContext({ sampleRate: 16000 });
    session.sampleRate = session.context.sampleRate;
    await session.context.audioWorklet.addModule("/pcm-worklet.js");
    session.source = session.context.createMediaStreamSource(session.stream);
    const frameSize = Math.max(160, Math.round(session.sampleRate * 0.1));
    session.node = new AudioWorkletNode(session.context, "pcm-capture", {
      processorOptions: { frameSize },
    });
    session.sink = session.context.createGain();
    session.sink.gain.value = 0;
    session.node.connect(session.sink);
    session.sink.connect(session.context.destination);
    session.source.connect(session.node);

    session.node.port.onmessage = (event) => {
      const { buffer } = event.data || {};
      if (!buffer) return;
      if (!session.ws || session.ws.readyState !== WebSocket.OPEN) return;
      if (session.ws.bufferedAmount > 262144) {
        session.dropped += 1;
        return;
      }
      session.ws.send(buffer);
      session.sentSamples += buffer.byteLength / 2;
    };
    if (session.context.state === "suspended") await session.context.resume();
  }

  async function stopCapture() {
    try {
      if (session.node) session.node.port.onmessage = null;
      if (session.node) session.node.disconnect();
      if (session.sink) session.sink.disconnect();
      if (session.source) session.source.disconnect();
      if (session.stream) session.stream.getTracks().forEach((track) => track.stop());
      if (session.context && session.context.state !== "closed") await session.context.close();
    } catch (error) {
      console.warn("capture teardown", error);
    }
    session.node = session.stream = session.source = session.sink = session.context = null;
  }

  // ---------------------------------------------------------------- session
  function sendJSON(payload) {
    if (session.ws && session.ws.readyState === WebSocket.OPEN) {
      session.ws.send(JSON.stringify(payload));
    }
  }

  async function start() {
    if (session.recording) return;
    session.recording = true;
    session.stopping = false;
    session.sentSamples = 0;
    session.dropped = 0;
    session.startedAt = performance.now();
    setRecordingUI(true);
    setStatus("detecting", "Connecting…");

    try {
      session.ws = new WebSocket(wsURL());
    } catch (error) {
      toast(`Cannot open the WebSocket: ${error.message}`);
      await stop();
      return;
    }

    session.ws.binaryType = "arraybuffer";

    session.ws.onopen = async () => {
      sendJSON({
        type: "start",
        language: ui.language.value,
        sample_rate: 16000,
        format: "pcm_s16le",
        keyterms: keytermList(),
        keyterm_boost: true,
      });
      try {
        await startCapture();
        setStatus("detecting", ui.language.value === "auto" ? "Detecting language…" : "Listening");
      } catch (error) {
        toast(`Microphone unavailable: ${error.message}`);
        await stop();
      }
    };

    session.ws.onmessage = (event) => {
      let message;
      try {
        message = JSON.parse(event.data);
      } catch (error) {
        return;
      }
      handleMessage(message);
    };

    session.ws.onclose = () => {
      if (session.stopping) return;
      finishSession();
    };
  }

  async function stop() {
    if (!session.recording) return;
    session.stopping = true;
    sendJSON({ type: "stop" });
    await stopCapture();
    setStatus("transcribing", "Finishing…");
    ui.stop.disabled = true;
    window.setTimeout(() => {
      if (session.ws && session.ws.readyState === WebSocket.OPEN) {
        session.ws.close();
        finishSession();
      }
    }, 4000);
  }

  function finishSession() {
    if (session.ws) {
      session.ws.onclose = null;
      try {
        session.ws.close();
      } catch (error) {
        /* already closed */
      }
    }
    session.ws = null;
    session.recording = false;
    session.stopping = false;
    setRecordingUI(false);
    ui.stop.disabled = false;
    setStatus("idle", "Idle");
    renderMetrics();
    listDevices();
  }

  function handleMessage(message) {
    logDebug(message.type);
    switch (message.type) {
      case "ready":
        session.ready = message;
        ui.dbgEngine.textContent = message.engine;
        ui.dbgModel.textContent = message.model;
        ui.dbgLang.textContent = message.language?.state || "—";
        break;
      case "vad":
        if (session.recording) {
          setStatus(message.speech ? "listening" : "detecting", message.speech ? "Listening" : "Waiting");
        }
        ui.meter.style.width = `${Math.min(100, (message.level || 0) * 260)}%`;
        break;
      case "language":
        ui.dbgLang.textContent = `${message.state} ${message.lang || ""}`.trim();
        if (session.recording && message.state === "locked" && message.lang) {
          setStatus("listening", `Listening · ${message.lang.toUpperCase()}`);
        }
        break;
      case "partial":
      case "final":
      case "revision":
        view.apply(message);
        if (message.type !== "partial") {
          ui.dbgPartials.textContent = view.counters.partials;
          ui.dbgRevisions.textContent = view.counters.revisions;
        }
        break;
      case "stats":
        session.stats = message;
        ui.metrics.textContent = `RTF ${(message.rtf ?? 0).toFixed(2)} · ${Math.round(
          message.decode_ms ?? 0
        )} ms decode · ${message.revisions ?? 0} revisions`;
        ui.dbgRtf.textContent = (message.rtf ?? 0).toFixed(3);
        ui.dbgDecode.textContent = `${Math.round(message.decode_ms ?? 0)} ms`;
        ui.dbgLang.textContent = `${message.language?.state || ""} ${message.language?.lang || ""}`.trim();
        break;
      case "error":
        toast(message.message);
        logDebug(`error ${message.code}: ${message.message}`);
        setStatus("error", "Error");
        break;
      case "done":
        session.stats = message;
        finishSession();
        break;
      default:
        break;
    }
    if (!ui.debug.hidden) {
      ui.dbgBuffer.textContent = `${session.ws ? Math.round(session.ws.bufferedAmount / 1024) : 0} KB`;
    }
  }

  // ------------------------------------------------------------------ clock
  function frame() {
    if (session.recording) {
      const audioClock = session.sentSamples / session.sampleRate - 0.12;
      view.tick(Math.max(0, audioClock));
    }
    requestAnimationFrame(frame);
  }

  function renderMetrics() {
    if (!session.stats) return;
    ui.metrics.textContent = `RTF ${(session.stats.rtf ?? 0).toFixed(2)} · ${Math.round(
      session.stats.decode_ms ?? 0
    )} ms decode · ${session.stats.revisions ?? 0} revisions`;
  }

  // ---------------------------------------------------------------- actions
  ui.record.addEventListener("click", start);
  ui.stop.addEventListener("click", stop);

  ui.settingsToggle.addEventListener("click", () => {
    const open = ui.settings.hidden;
    ui.settings.hidden = !open;
    ui.settingsToggle.setAttribute("aria-expanded", String(open));
  });

  ui.debugToggle.addEventListener("click", () => {
    const open = ui.debug.hidden;
    ui.debug.hidden = !open;
    ui.debugToggle.setAttribute("aria-expanded", String(open));
    if (open && session.stats) handleMessage({ ...session.stats, type: "stats" });
  });

  ui.keyterms.addEventListener("change", () => {
    if (session.recording) {
      sendJSON({ type: "config", keyterms: keytermList() });
      logDebug(`keyterms -> ${keytermList().join(", ")}`);
    }
  });

  ui.language.addEventListener("change", () => {
    if (session.recording) sendJSON({ type: "config", language: ui.language.value });
  });

  ui.copy.addEventListener("click", async () => {
    const text = view.plainText();
    if (!text) return toast("Nothing to copy yet");
    try {
      await navigator.clipboard.writeText(text);
      toast("Transcript copied");
    } catch (error) {
      toast("Clipboard refused; select the text manually");
    }
  });

  function download(extension, content, type) {
    if (!content) return toast("Nothing to save yet");
    const blob = new Blob([content], { type });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `transcript-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.${extension}`;
    link.click();
    URL.revokeObjectURL(url);
  }

  ui.txt.addEventListener("click", () => download("txt", view.plainText(), "text/plain;charset=utf-8"));
  ui.srt.addEventListener("click", () => download("srt", view.srt(), "text/plain;charset=utf-8"));
  ui.clear.addEventListener("click", () => view.clear());

  document.addEventListener("keydown", (event) => {
    const typing = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName);
    if (typing) return;
    if (event.key === " " && (event.metaKey || event.ctrlKey) && event.shiftKey) {
      event.preventDefault();
      if (session.recording) stop();
      else start();
    }
  });

  if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
    navigator.mediaDevices.addEventListener("devicechange", listDevices);
  }
  listDevices();
  requestAnimationFrame(frame);
})();
