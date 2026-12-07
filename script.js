const recordButton = document.getElementById("recordButton");
const stopRecordButton = document.getElementById("stopRecordButton");
const uploadFileButton = document.getElementById("uploadFileButton");
const protocolSelect = document.getElementById("protocolSelect");
stopRecordButton.style.display = "none";
const textOutput = document.getElementById("textOutput");
const durationTxt = document.getElementById("duration");

let isRecording = false;
const apiURL = "localhost:5000";
let mediaRecorder;
let socket;

function startRecording() {
  isRecording = true;
  uploadFileButton.disabled = true;
  recordButton.style.display = "none";
  stopRecordButton.style.display = "block";
  protocolSelect.disabled = true;
  if (protocolSelect.value === "websocket") {
    this.connectToSocket(
      () =>
        startMicrophoneCapture(
          sendAudioChunk,
          finishWebSocket,
          sendAudioType
        ),
      (result) => displayResult(result)
    );
  } else {
    startMicrophoneCapture(() => {}, async (audioChunks) => {
      const result = await sendThroughHTTP(audioChunks, mediaRecorder.mimeType);
      displayResult(result, true);
    });
  }
}

function stopRecording() {
  if (mediaRecorder?.state === "recording") {
    // onstop sends `done` in websocket mode, after the last chunk is flushed.
    mediaRecorder.stop();
  }
  resetRecordingUI();
}

function resetRecordingUI() {
  isRecording = false;
  recordButton.style.display = "block";
  stopRecordButton.style.display = "none";
  protocolSelect.disabled = false;
  uploadFileButton.disabled = false;
}

function startMicrophoneCapture(ondataavailable, onstop, onstart) {
  recordMicrophone(1000, ondataavailable, onstop, onstart).catch((error) => {
    console.error("Microphone recording failed:", error);
    alert(`Microphone recording failed: ${error.message}`);
    resetRecordingUI();
  });
}

function connectToSocket(connexionCallback, transcriptionCallback) {
  socket = new WebSocket(`ws://${apiURL}/ws`);

  socket.addEventListener("open", () => {
    console.log("Connected to websocket");
    connexionCallback();
  });

  socket.addEventListener("message", (message) => {
    try {
      transcriptionCallback(JSON.parse(message.data));
    } catch (error) {
      console.error("Unexpected websocket message:", message.data, error);
    }
  });

  socket.addEventListener("close", () => {
    socket = null;
  });
}

function audioTypeOf(mimeType) {
  const normalized = (mimeType || "").split(";")[0].trim().toLowerCase();
  return normalized || "audio/webm";
}

// Containers the backend can decode, in order of preference. Firefox records
// Ogg/Opus and Chrome WebM/Opus, so pick explicitly instead of relying on the
// browser default.
const AUDIO_MIME_TYPES = [
  "audio/webm;codecs=opus",
  "audio/webm",
  "audio/ogg;codecs=opus",
  "audio/ogg",
];

function preferredAudioType() {
  if (typeof MediaRecorder === "undefined") return "";
  if (typeof MediaRecorder.isTypeSupported !== "function") return "";
  return AUDIO_MIME_TYPES.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

// The server expects the MIME type as the first (text) frame of the connection.
function sendAudioType(audioType) {
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(audioType);
  }
}

// Bytes already sent are processed before this frame, so the server can close
// the connection once the last chunk has been transcribed.
function finishWebSocket() {
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send("done");
  }
}

function sendAudioChunk(chunk) {
  if (!socket || socket.readyState !== WebSocket.OPEN) return;
  const size = chunk.size ?? chunk.byteLength ?? 0;
  if (size > 0) {
    socket.send(chunk);
  }
}

async function recordAndSendToWebSocket() {}

async function recordMicrophone(
  timeslice = 1000,
  ondataavailable = () => {},
  onstop = () => {},
  onstart = () => {}
) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert("Your browser does not support audio recording.");
    return;
  }

  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    },
  });
  const recorderOptions = preferredAudioType();
  mediaRecorder = new MediaRecorder(
    stream,
    recorderOptions ? { mimeType: recorderOptions } : undefined
  );
  const audioChunks = [];

  mediaRecorder.ondataavailable = (event) => {
    ondataavailable(event.data);
    audioChunks.push(event.data);
  };

  mediaRecorder.onstop = async () => {
    stream.getTracks().forEach((track) => track.stop());
    onstop(audioChunks);
  };

  // `start` fires before the first `dataavailable`, so the audio type is always
  // sent before any audio chunk.
  mediaRecorder.addEventListener("start", () =>
    onstart(audioTypeOf(mediaRecorder.mimeType))
  );

  mediaRecorder.start(timeslice);
}

async function sendThroughHTTP(audioChunks, mimeType) {
  const audioBlob = new Blob(audioChunks, {
    type: mimeType,
  });
  const formData = new FormData();
  const extension = audioTypeOf(mimeType).split("/")[1] || "webm";
  formData.append("file", audioBlob, `recording.${extension}`);

  const response = await fetch(`http://${apiURL}/transcribe`, {
    headers: {
      "X-Audio-Type": mimeType,
    },
    method: "POST",
    body: formData,
  });

  return await response.json();
}

function uploadFile() {
  const fileInput = document.createElement("input");
  fileInput.type = "file";
  fileInput.accept = "audio/*";
  fileInput.click();

  fileInput.addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (protocolSelect.value === "websocket") {
      this.connectToSocket(
        () => {
          sendAudioType(audioTypeOf(file.type));
          readFile(
            file,
            (chunk) => sendAudioChunk(chunk),
            finishWebSocket
          );
        },
        (result) => displayResult(result)
      );
    } else {
      const result = await sendThroughHTTP([file], file.type);
      displayResult(result, true);
    }
  });
}

function displayResult(result, clear = false) {
  if (!result || result.error) {
    console.error("Transcription failed:", result?.error);
    return;
  }
  const transcription = result.transcription || "";
  textOutput.textContent = clear
    ? transcription
    : `${textOutput.textContent} ${transcription}`.trim();
  durationTxt.textContent = result.duration;
}

function readFile(file, onloadCallback, onendCallback = () => {}) {
  if (file) {
    const chunkSize = 64 * 1024; // 64 KB chunks
    const fileReader = new FileReader();
    let offset = 0;

    fileReader.onload = function (e) {
      const chunk = e.target.result;
      onloadCallback(chunk);
      offset += chunk.byteLength;

      if (offset < file.size) {
        readSlice(offset);
      } else {
        onendCallback();
      }
    };

    function readSlice(o) {
      const slice = file.slice(offset, o + chunkSize);
      fileReader.readAsArrayBuffer(slice);
    }

    readSlice(0);
  }
}
