const TARGET_RATE = 16000;
const MIN_SECONDS = 0.35;

const micButton = document.getElementById("mic");
const prompt = document.getElementById("prompt");
const status = document.getElementById("status");
const sourceSelect = document.getElementById("source");
const MIC_KEY = "namaste-mic-id";

let stream = null;
let audioContext = null;
let sourceNode = null;
let captureNode = null;
let muteNode = null;
let pcmParts = [];
let pcmSamples = 0;
let resampleIndex = 0;
let recording = false;
let busy = false;
let micsListed = false;
let micPrompted = false;

function setStatus(text, isError) {
  status.textContent = text;
  status.classList.toggle("error", Boolean(isError));
}

async function refreshCount() {
  try {
    const response = await fetch("/api/samples");
    if (!response.ok) return;
    const data = await response.json();
    if (!recording && !busy && data.count > 0) {
      setStatus(data.count === 1 ? "1 sample saved" : `${data.count} samples saved`, false);
    }
  } catch (_err) {
    /* page still works if the count request fails */
  }
}

const WORKLET_SOURCE = `
class PcmCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const target = (options.processorOptions && options.processorOptions.targetRate) || 16000;
    this.ratio = sampleRate / target;
    this.pos = 0;
  }
  process(inputs) {
    const channels = inputs[0];
    if (!channels || !channels[0]) return true;
    const frames = channels[0].length;
    const count = channels.length;
    const kept = [];
    for (let i = 0; i < frames; i++) {
      this.pos += 1;
      if (this.pos < this.ratio) continue;
      this.pos -= this.ratio;
      let sum = 0;
      for (let c = 0; c < count; c++) sum += channels[c][i];
      const sample = Math.max(-1, Math.min(1, sum / count));
      kept.push(sample < 0 ? sample * 0x8000 : sample * 0x7fff);
    }
    if (kept.length) {
      const pcm = new Int16Array(kept);
      this.port.postMessage(pcm, [pcm.buffer]);
    }
    return true;
  }
}
registerProcessor("pcm-capture", PcmCapture);
`;

function rememberPcm(pcm) {
  pcmParts.push(pcm);
  pcmSamples += pcm.length;
}

function consumeFloat(channel, inputRate) {
  const ratio = inputRate / TARGET_RATE;
  const kept = [];
  while (resampleIndex < channel.length) {
    const i0 = Math.floor(resampleIndex);
    const i1 = Math.min(i0 + 1, channel.length - 1);
    const frac = resampleIndex - i0;
    const sample = channel[i0] * (1 - frac) + channel[i1] * frac;
    const clamped = Math.max(-1, Math.min(1, sample));
    kept.push(clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff);
    resampleIndex += ratio;
  }
  resampleIndex -= channel.length;
  if (kept.length) rememberPcm(new Int16Array(kept));
}

function wavFromPcm() {
  const pcm = new Int16Array(pcmSamples);
  let offset = 0;
  for (const part of pcmParts) {
    pcm.set(part, offset);
    offset += part.length;
  }
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) {
    const level = pcm[i] < 0 ? -pcm[i] : pcm[i];
    if (level > peak) peak = level;
  }
  if (peak > 80 && peak < 24000) {
    const gain = 24000 / peak;
    for (let i = 0; i < pcm.length; i++) {
      let value = pcm[i] * gain;
      if (value > 32767) value = 32767;
      if (value < -32768) value = -32768;
      pcm[i] = value;
    }
  }
  const header = new ArrayBuffer(44);
  const view = new DataView(header);
  const write = (at, text) => {
    for (let i = 0; i < text.length; i++) view.setUint8(at + i, text.charCodeAt(i));
  };
  write(0, "RIFF");
  view.setUint32(4, 36 + pcm.byteLength, true);
  write(8, "WAVE");
  write(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, TARGET_RATE, true);
  view.setUint32(28, TARGET_RATE * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  write(36, "data");
  view.setUint32(40, pcm.byteLength, true);
  return {
    wav: new Blob([header, pcm], { type: "audio/wav" }),
    peak,
    seconds: pcmSamples / TARGET_RATE,
  };
}

async function upload(wav) {
  const response = await fetch("/api/samples", {
    method: "POST",
    headers: { "Content-Type": "audio/wav" },
    body: wav,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || "Could not save the recording.");
  return data;
}

function stopTracks() {
  if (stream) stream.getTracks().forEach((track) => track.stop());
  stream = null;
}

function releaseCapture() {
  if (captureNode) captureNode.disconnect();
  if (sourceNode) sourceNode.disconnect();
  if (muteNode) muteNode.disconnect();
  captureNode = null;
  sourceNode = null;
  muteNode = null;
  if (audioContext) {
    audioContext.close();
    audioContext = null;
  }
  stopTracks();
}

function rememberedMic() {
  return sourceSelect.value || localStorage.getItem(MIC_KEY) || "";
}

async function listMics(requestPermission) {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  if (requestPermission) {
    const probe = await navigator.mediaDevices.getUserMedia({ audio: true });
    probe.getTracks().forEach((track) => track.stop());
  }
  const devices = await navigator.mediaDevices.enumerateDevices();
  const inputs = devices.filter((device) => device.kind === "audioinput" && device.deviceId);
  const previous = rememberedMic();
  sourceSelect.replaceChildren();
  const fallback = document.createElement("option");
  fallback.value = "";
  fallback.textContent = "Default microphone";
  sourceSelect.append(fallback);
  inputs.forEach((device, index) => {
    const option = document.createElement("option");
    option.value = device.deviceId;
    option.textContent = device.label || `Microphone ${index + 1}`;
    sourceSelect.append(option);
  });
  const stillThere = [...sourceSelect.options].some((option) => option.value === previous && previous);
  sourceSelect.value = stillThere ? previous : "";
  micsListed = inputs.some((device) => device.label);
}

async function attachCapture(context, mediaStream) {
  sourceNode = context.createMediaStreamSource(mediaStream);
  pcmParts = [];
  pcmSamples = 0;
  resampleIndex = 0;
  if (context.audioWorklet) {
    try {
      const url = URL.createObjectURL(new Blob([WORKLET_SOURCE], { type: "application/javascript" }));
      await context.audioWorklet.addModule(url);
      URL.revokeObjectURL(url);
      captureNode = new AudioWorkletNode(context, "pcm-capture", {
        processorOptions: { targetRate: TARGET_RATE },
      });
      captureNode.port.onmessage = (event) => rememberPcm(event.data);
      muteNode = context.createGain();
      muteNode.gain.value = 0;
      sourceNode.connect(captureNode);
      captureNode.connect(muteNode);
      muteNode.connect(context.destination);
      return;
    } catch (_err) {
      captureNode = null;
    }
  }
  captureNode = context.createScriptProcessor(4096, 1, 1);
  captureNode.onaudioprocess = (event) => {
    consumeFloat(event.inputBuffer.getChannelData(0), context.sampleRate);
  };
  muteNode = context.createGain();
  muteNode.gain.value = 0;
  sourceNode.connect(captureNode);
  captureNode.connect(muteNode);
  muteNode.connect(context.destination);
}

async function startRecording() {
  setStatus("", false);
  audioContext = new AudioContext();
  const audio = {
    channelCount: 1,
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: true,
  };
  if (sourceSelect.value) audio.deviceId = { exact: sourceSelect.value };
  stream = await navigator.mediaDevices.getUserMedia({ audio });
  await listMics(false);
  sourceSelect.disabled = true;
  await audioContext.resume();
  await attachCapture(audioContext, stream);
  recording = true;
  micButton.setAttribute("aria-pressed", "true");
  micButton.setAttribute("aria-label", "Stop recording");
  prompt.textContent = "Tap the mic again to stop";
}

async function stopRecording() {
  recording = false;
  busy = true;
  micButton.disabled = true;
  micButton.setAttribute("aria-pressed", "false");
  prompt.textContent = "Tap on the mic and say the wake word";
  if (captureNode) captureNode.disconnect();
  if (sourceNode) sourceNode.disconnect();
  await new Promise((resolve) => setTimeout(resolve, 40));
  const clip = wavFromPcm();
  releaseCapture();

  pcmParts = [];
  pcmSamples = 0;
  if (clip.seconds < MIN_SECONDS) {
    busy = false;
    micButton.disabled = false;
    sourceSelect.disabled = false;
    micButton.setAttribute("aria-label", "Start recording");
    setStatus("That was too short. Say namaste, then tap the mic again.", true);
    return;
  }
  if (clip.peak < 80) {
    busy = false;
    micButton.disabled = false;
    sourceSelect.disabled = false;
    micButton.setAttribute("aria-label", "Start recording");
    setStatus("The microphone did not pick up any sound. Move closer and try again.", true);
    return;
  }

  setStatus("Saving…", false);
  try {
    const saved = await upload(clip.wav);
    setStatus(`Saved ${saved.file}`, false);
  } catch (err) {
    setStatus(err.message || "Could not save the recording.", true);
  } finally {
    busy = false;
    micButton.disabled = false;
    sourceSelect.disabled = false;
    micButton.setAttribute("aria-label", "Start recording");
  }
}

micButton.addEventListener("click", async () => {
  if (busy) return;
  try {
    if (recording) await stopRecording();
    else await startRecording();
  } catch (err) {
    releaseCapture();
    recording = false;
    busy = false;
    micButton.disabled = false;
    micButton.setAttribute("aria-pressed", "false");
    micButton.setAttribute("aria-label", "Start recording");
    prompt.textContent = "Tap on the mic and say the wake word";
    const denied = err && err.name === "NotAllowedError";
    const missing = err && (err.name === "NotFoundError" || err.name === "OverconstrainedError");
    setStatus(
      denied
        ? "Allow the microphone for this page, then tap the mic again."
        : missing
          ? "That microphone is not available. Pick another one."
          : "The microphone could not start. Tap the mic to try again.",
      true
    );
  }
});

sourceSelect.addEventListener("pointerdown", async (event) => {
  if (micsListed || micPrompted || recording || busy) return;
  event.preventDefault();
  micPrompted = true;
  try {
    await listMics(true);
  } catch (err) {
    const denied = err && err.name === "NotAllowedError";
    setStatus(
      denied
        ? "Allow the microphone to see the device list."
        : "Could not list microphones.",
      true
    );
  }
});

sourceSelect.addEventListener("change", () => {
  localStorage.setItem(MIC_KEY, sourceSelect.value);
});

if (navigator.mediaDevices?.addEventListener) {
  navigator.mediaDevices.addEventListener("devicechange", () => {
    if (!recording) listMics(false);
  });
}

listMics(false);
refreshCount();
