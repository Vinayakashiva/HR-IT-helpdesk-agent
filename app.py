import base64, os, re, tempfile, threading
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import edge_tts
import gradio as gr
import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from faster_whisper import WhisperModel
from gtts import gTTS
from agent import BASE_URL, MODEL, answer, get_client, get_docs
from guardrails import redact

_stt = None
_stt_lock = threading.Lock()
_kokoro = None
_kokoro_voices = {}
_kokoro_lock = threading.Lock()

KOKORO_REPO = "hexgrad/Kokoro-82M"
KOKORO_LANG_CODE = "a"
KOKORO_WEIGHTS = {"af_nicole": 0.55, "af_heart": 0.30, "af_bella": 0.15}
KOKORO_SPEED = float(os.getenv("KOKORO_SPEED", "0.88"))
KOKORO_PAUSE_MS = int(os.getenv("KOKORO_PAUSE_MS", "70"))
KOKORO_SAMPLE_RATE = 24000

STT_PROMPT = (
    "Hey. Hey assistant. HR IT helpdesk. Employee IDs E101, E102, E103. Annual leave, sick leave, "
    "parental leave, probation, remote work, VPN, MFA, password, expense claim, create ticket."
)
WAKE_RE = re.compile(r"\b(?:hey|hay)\b", re.I)
STRIP_WAKE_RE = re.compile(r"^\s*(?:(?:hey|hay)(?:\s+(?:there|assistant))?[\s,.:;!?-]*)+", re.I)
FILLER_NOISE = frozenset({"", ".", "..", "...", "you", "you.", "thank you", "thank you.", "thanks", "thanks for watching", "thanks for watching."})

KOKORO_SINGLE_VOICES = {
    "Kokoro: af_heart (Warm)": "af_heart",
    "Kokoro: af_bella (Soft)": "af_bella",
    "Kokoro: af_nicole (Calm)": "af_nicole",
    "Kokoro: am_adam (Male)": "am_adam",
}
TTS_VOICES = [
    "Sanju (Kokoro blend)",
    *KOKORO_SINGLE_VOICES.keys(),
    "en-US-AriaNeural",
    "en-US-GuyNeural",
    "en-IN-NeerjaNeural",
    "en-GB-SoniaNeural",
]
DEFAULT_VOICE = os.getenv("TTS_VOICE", TTS_VOICES[0])


def _hf_cache_has_kokoro() -> bool:
    base = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface"), "hub"
    )
    snap = os.path.join(base, "models--hexgrad--Kokoro-82M", "snapshots")
    try:
        return any(os.listdir(os.path.join(snap, d)) for d in os.listdir(snap))
    except OSError:
        return False


def get_stt() -> WhisperModel:
    global _stt
    if _stt is None:
        with _stt_lock:
            if _stt is None:
                _stt = WhisperModel(os.getenv("STT_MODEL", "base.en"), device="cpu", compute_type="int8")
    return _stt


def get_kokoro(voice_label: str = TTS_VOICES[0]):
    global _kokoro
    with _kokoro_lock:
        if _kokoro is None:
            if _hf_cache_has_kokoro():
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
            import torch
            threads = min(12, max(8, os.cpu_count() or 8))
            if torch.get_num_threads() < threads:
                torch.set_num_threads(threads)
            from kokoro import KPipeline
            pipeline = KPipeline(lang_code=KOKORO_LANG_CODE, repo_id=KOKORO_REPO)
            _kokoro_voices[TTS_VOICES[0]] = sum(
                w * pipeline.load_single_voice(name) for name, w in KOKORO_WEIGHTS.items()
            )
            _kokoro = pipeline
        if voice_label not in _kokoro_voices:
            single_id = KOKORO_SINGLE_VOICES.get(voice_label)
            if single_id:
                _kokoro_voices[voice_label] = _kokoro.load_single_voice(single_id)
            else:
                return _kokoro, _kokoro_voices[TTS_VOICES[0]]
    return _kokoro, _kokoro_voices[voice_label]


def _warmup() -> None:
    """Pre-load Chroma, Whisper, Kokoro voice blend, and warm Ollama at startup."""
    for fn in (get_docs, get_stt, get_kokoro):
        try:
            fn()
        except Exception:
            pass
    try:
        pipeline, voice_tensor = get_kokoro()
        next(iter(pipeline("Hi.", voice=voice_tensor, speed=KOKORO_SPEED)), None)
    except Exception:
        pass
    try:
        kwargs = {"reasoning_effort": "none"} if ("11434" in BASE_URL and "qwen3" in MODEL.lower()) else {}
        get_client().chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1,
            **kwargs,
        )
    except Exception:
        pass


def _clean_for_speech(reply: str) -> str:
    body = reply.split("Source:")[0].strip() or reply.strip()
    body = re.sub(r"[`*_#]+", "", body)
    body = re.sub(r"\b[hH]mm+\b", "Mm", body)
    body = re.sub(r"\b[aA]{2,}\b", "Ah", body)
    return re.sub(r"\s+", " ", body).strip()


def _synthesize_kokoro_wav(text: str, voice_label: str = TTS_VOICES[0]) -> str:
    pipeline, voice_tensor = get_kokoro(voice_label)
    pause = np.zeros(int(KOKORO_SAMPLE_RATE * (KOKORO_PAUSE_MS / 1000.0)), dtype=np.float32)
    chunks = []
    for _g, _p, audio in pipeline(text, voice=voice_tensor, speed=KOKORO_SPEED):
        arr = np.asarray(audio, dtype=np.float32)
        if arr.size:
            if chunks:
                chunks.append(pause)
            chunks.append(arr)
    if not chunks:
        raise RuntimeError("Kokoro produced empty audio.")
    out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    sf.write(out, np.clip(np.concatenate(chunks), -1.0, 1.0), KOKORO_SAMPLE_RATE)
    return out


async def _synthesize(text: str, voice: str) -> tuple[str, str]:
    if not voice or voice == TTS_VOICES[0] or voice in KOKORO_SINGLE_VOICES:
        try:
            return _synthesize_kokoro_wav(text, voice or TTS_VOICES[0]), "audio/wav"
        except Exception:
            pass
    out = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False).name
    try:
        target = voice if (voice and voice != TTS_VOICES[0] and voice not in KOKORO_SINGLE_VOICES) else "en-US-AriaNeural"
        await edge_tts.Communicate(text, target).save(out)
    except Exception:
        gTTS(text).save(out)
    return out, "audio/mpeg"


def _transcribe_file(path: str, *, wake_mode: bool = False) -> str:
    # Normalize quiet browser mic audio before Whisper so soft "Hey" triggers reliably.
    norm_path = path
    try:
        samples, sr = sf.read(path, dtype="float32")
        if samples.size > 0:
            peak = float(np.max(np.abs(samples)))
            if 1e-4 < peak < 0.35:
                norm_path = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
                sf.write(norm_path, np.clip(samples * (0.5 / peak), -1.0, 1.0), sr)
    except Exception:
        norm_path = path

    try:
        segments, _ = get_stt().transcribe(
            norm_path,
            language="en",
            initial_prompt=STT_PROMPT,
            vad_filter=not wake_mode,
            beam_size=1,
        )
        heard = " ".join(s.text.strip() for s in segments).strip()
    finally:
        if norm_path != path:
            try:
                os.remove(norm_path)
            except OSError:
                pass

    if heard.lower() in FILLER_NOISE:
        return ""
    return heard


async def process_voice_bytes(audio_bytes: bytes, mode: str, voice: str) -> dict:
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    try:
        with open(tmp, "wb") as f:
            f.write(audio_bytes)
        heard = _transcribe_file(tmp, wake_mode=(mode != "active"))
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass

    if mode != "active":
        print(f"[Wake STT] heard={heard!r}")

    if not heard:
        return {"woke": mode == "active", "heard": "", "reply": "", "audio_b64": "", "mime": "", "blocked": False}

    query = heard
    if mode != "active":
        if not WAKE_RE.search(heard):
            return {"woke": False, "heard": "", "reply": "", "audio_b64": "", "mime": "", "blocked": False}
        query = STRIP_WAKE_RE.sub("", heard).strip()
        if not query or query.lower() in FILLER_NOISE:
            reply = "Yes, how can I help?"
            out_path, mime = await _synthesize(reply, voice)
            try:
                with open(out_path, "rb") as f:
                    audio_b64 = base64.b64encode(f.read()).decode("ascii")
            finally:
                try:
                    os.remove(out_path)
                except OSError:
                    pass
            return {"woke": True, "heard": redact(heard), "reply": reply, "audio_b64": audio_b64, "mime": mime, "blocked": False}

    reply = await answer(query)  # same guardrails as text
    blocked = reply.startswith("Blocked:") or reply.startswith("I can only help")
    out_path, mime = await _synthesize(_clean_for_speech(reply), voice)
    try:
        with open(out_path, "rb") as f:
            audio_b64 = base64.b64encode(f.read()).decode("ascii")
    finally:
        try:
            os.remove(out_path)
        except OSError:
            pass
    return {"woke": True, "heard": redact(heard), "reply": reply, "audio_b64": audio_b64, "mime": mime, "blocked": blocked}


async def text_chat(question):
    return await answer(question)


WAVE_HTML = """
<div id="sanju-wave-card" style="background:linear-gradient(135deg,#090d16,#111827);border:1px solid #1f2937;border-radius:16px;padding:14px 18px;box-shadow:0 10px 30px rgba(0,0,0,.35);">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;gap:12px;">
    <span style="font-size:13px;font-weight:600;color:#e2e8f0;letter-spacing:.4px;">HR / IT Voice Assistant · Say "Hey" to wake (20s idle sleep)</span>
    <span id="sanju-wave-state" style="font-size:11px;font-weight:700;padding:3px 10px;border-radius:999px;background:rgba(148,163,184,.16);color:#94a3b8;letter-spacing:.8px;white-space:nowrap;">OFF</span>
  </div>
  <canvas id="sanju-wave-canvas" width="900" height="120" style="width:100%;height:120px;display:block;"></canvas>
</div>
"""

WAVE_JS = """
(() => {
  const canvas = element.querySelector('#sanju-wave-canvas');
  const badge = element.querySelector('#sanju-wave-state');
  if (!canvas || canvas.dataset.init) return;
  canvas.dataset.init = '1';
  const ctx = canvas.getContext('2d');
  const GRADIENTS = {
    OFF: ['#475569', '#64748b', '#475569'],
    SLEEP: ['#6366f1', '#818cf8', '#38bdf8'],
    LISTENING: ['#2dd4bf', '#38bdf8', '#60a5fa'],
    THINKING: ['#818cf8', '#a855f7', '#38bdf8'],
    SPEAKING: ['#22d3ee', '#a855f7', '#f472b6'],
    BLOCKED: ['#f97316', '#f43f5e', '#ef4444'],
  };

  let state = 'OFF';
  let assistantOn = false;
  let active = false;
  let lastActivityAt = 0;
  let phase = 0;
  let amp = 0.04;
  let freqScale = 1.0;

  let audioCtx = null;
  let micStream = null;
  let micSource = null;
  let micAnalyser = null;
  let micProc = null;
  let micData = null;

  let spkAnalyser = null;
  let spkData = null;
  let currentAudio = null;

  const INACTIVE_MS = 20000;
  const TARGET_SR = 16000;
  const VAD_RMS = 0.007;
  const SILENCE_WAKE_MS = 450;
  const SILENCE_ACTIVE_MS = 750;
  const MAX_UTT_MS = 10000;
  const PRE_ROLL_CHUNKS = 8;

  let micGain = null;

  let preRoll = [];
  let recordingChunks = [];
  let isSpeakingMic = false;
  let lastVoiceAt = 0;
  let uttStartAt = 0;
  let busy = false;

  function updateBadge(text, key) {
    if (!badge) return;
    badge.textContent = text;
    const c = (GRADIENTS[key] || GRADIENTS.OFF)[0];
    badge.style.color = c;
    badge.style.background = c + '24';
  }

  function setState(next, label) {
    state = next;
    updateBadge(label || next, next);
  }

  function setBoxValue(elemId, val) {
    const ta = document.querySelector('#' + elemId + ' textarea');
    if (!ta) return;
    ta.value = val;
    ta.dispatchEvent(new Event('input', { bubbles: true }));
  }

  function downsample(float32, inRate, outRate) {
    if (inRate === outRate) return float32;
    const ratio = inRate / outRate;
    const newLen = Math.round(float32.length / ratio);
    const res = new Float32Array(newLen);
    let offsetResult = 0;
    let offsetBuffer = 0;
    while (offsetResult < newLen) {
      const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
      let accum = 0, count = 0;
      for (let i = offsetBuffer; i < nextOffsetBuffer && i < float32.length; i++) {
        accum += float32[i];
        count++;
      }
      res[offsetResult++] = count ? accum / count : 0;
      offsetBuffer = nextOffsetBuffer;
    }
    return res;
  }

  function encodeWav(samples, sampleRate) {
    const buf = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buf);
    const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
    writeStr(0, 'RIFF');
    view.setUint32(4, 36 + samples.length * 2, true);
    writeStr(8, 'WAVE');
    writeStr(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, 'data');
    view.setUint32(40, samples.length * 2, true);
    let off = 44;
    for (let i = 0; i < samples.length; i++, off += 2) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    }
    return new Blob([view], { type: 'audio/wav' });
  }

  async function playAudioB64(b64, mime, blocked) {
    if (!b64) return;
    if (currentAudio) {
      try { currentAudio.pause(); } catch (_) {}
      currentAudio = null;
    }
    const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
    const url = URL.createObjectURL(new Blob([bytes], { type: mime || 'audio/wav' }));
    const aud = new Audio(url);
    currentAudio = aud;
    try {
      if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      if (audioCtx.state === 'suspended') await audioCtx.resume();
      const src = audioCtx.createMediaElementSource(aud);
      spkAnalyser = audioCtx.createAnalyser();
      spkAnalyser.fftSize = 256;
      spkData = new Uint8Array(spkAnalyser.frequencyBinCount);
      src.connect(spkAnalyser);
      spkAnalyser.connect(audioCtx.destination);
    } catch (_) {}

    setState(blocked ? 'BLOCKED' : 'SPEAKING', blocked ? 'BLOCKED' : 'SPEAKING');
    await new Promise((resolve) => {
      const done = () => {
        URL.revokeObjectURL(url);
        spkAnalyser = null;
        if (currentAudio === aud) currentAudio = null;
        resolve();
      };
      aud.onended = done;
      aud.onerror = done;
      aud.play().catch(done);
    });
  }

  async function sendUtterance(chunks) {
    busy = true;
    const total = chunks.reduce((a, c) => a + c.length, 0);
    const merged = new Float32Array(total);
    let off = 0;
    for (const c of chunks) { merged.set(c, off); off += c.length; }
    const wavBlob = encodeWav(merged, TARGET_SR);

    const prevActive = active;
    if (active) setState('THINKING', 'THINKING...');
    try {
      const fd = new FormData();
      fd.append('audio', wavBlob, 'utt.wav');
      fd.append('mode', active ? 'active' : 'wake');
      fd.append('voice', window.__helpdeskVoice || 'Sanju (Kokoro blend)');
      const resp = await fetch('/api/voice', { method: 'POST', body: fd });
      const data = await resp.json();
      if (!assistantOn) return;
      if (data.woke) {
        active = true;
        lastActivityAt = Date.now();
        if (data.heard) setBoxValue('voice-heard', data.heard);
        if (data.reply) setBoxValue('voice-answer', data.reply);
        if (data.audio_b64) {
          await playAudioB64(data.audio_b64, data.mime, data.blocked);
          lastActivityAt = Date.now();
        }
      } else {
        active = prevActive;
      }
    } catch (err) {
      console.error('voice turn error', err);
    } finally {
      busy = false;
      if (assistantOn) {
        if (active) {
          const left = Math.max(0, Math.ceil((INACTIVE_MS - (Date.now() - lastActivityAt)) / 1000));
          setState('LISTENING', 'LISTENING (' + left + 's)');
        } else {
          setState('SLEEP', 'SLEEP — say "Hey"');
        }
      }
    }
  }

  async function startAssistant() {
    const btn = document.querySelector('#handsfree-btn button') || document.querySelector('#handsfree-btn');
    try {
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true }
      });
      audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
      if (audioCtx.state === 'suspended') await audioCtx.resume();
      micSource = audioCtx.createMediaStreamSource(micStream);
      micAnalyser = audioCtx.createAnalyser();
      micAnalyser.fftSize = 256;
      micData = new Uint8Array(micAnalyser.frequencyBinCount);
      micProc = audioCtx.createScriptProcessor(4096, 1, 1);

      micProc.onaudioprocess = (e) => {
        if (!assistantOn || busy || state === 'SPEAKING' || state === 'BLOCKED') return;
        const input = e.inputBuffer.getChannelData(0);
        const down = downsample(input, audioCtx.sampleRate, TARGET_SR);
        let sum = 0;
        for (let i = 0; i < down.length; i++) sum += down[i] * down[i];
        const rms = Math.sqrt(sum / down.length);
        const now = Date.now();

        if (rms > VAD_RMS) {
          if (!isSpeakingMic) {
            isSpeakingMic = true;
            uttStartAt = now;
            recordingChunks = preRoll.slice();
            if (!active) updateBadge('CHECKING "HEY"...', 'SLEEP');
          }
          lastVoiceAt = now;
          if (active) lastActivityAt = now;
          recordingChunks.push(down);
          if (now - uttStartAt >= MAX_UTT_MS) {
            const toSend = recordingChunks;
            isSpeakingMic = false;
            recordingChunks = [];
            sendUtterance(toSend);
          }
        } else if (isSpeakingMic) {
          recordingChunks.push(down);
          const silenceLimit = active ? SILENCE_ACTIVE_MS : SILENCE_WAKE_MS;
          if (now - lastVoiceAt >= silenceLimit) {
            const toSend = recordingChunks;
            isSpeakingMic = false;
            recordingChunks = [];
            sendUtterance(toSend);
          }
        } else {
          preRoll.push(down);
          if (preRoll.length > PRE_ROLL_CHUNKS) preRoll.shift();
        }
      };

      micGain = audioCtx.createGain();
      micGain.gain.value = 0;
      micSource.connect(micAnalyser);
      micAnalyser.connect(micProc);
      micProc.connect(micGain);
      micGain.connect(audioCtx.destination);

      assistantOn = true;
      active = false;
      isSpeakingMic = false;
      setState('SLEEP', 'SLEEP — say "Hey"');
      if (btn) btn.textContent = 'Stop Voice Assistant';
    } catch (err) {
      setState('BLOCKED', 'MIC PERMISSION DENIED');
      console.error(err);
    }
  }

  function stopAssistant() {
    assistantOn = false;
    active = false;
    isSpeakingMic = false;
    busy = false;
    if (currentAudio) { try { currentAudio.pause(); } catch (_) {} currentAudio = null; }
    if (micProc) { try { micProc.disconnect(); } catch (_) {} micProc = null; }
    if (micGain) { try { micGain.disconnect(); } catch (_) {} micGain = null; }
    if (micSource) { try { micSource.disconnect(); } catch (_) {} micSource = null; }
    if (micStream) { micStream.getTracks().forEach(t => t.stop()); micStream = null; }
    micAnalyser = null;
    const btn = document.querySelector('#handsfree-btn button') || document.querySelector('#handsfree-btn');
    if (btn) btn.textContent = 'Start Assistant ("Hey")';
    setState('OFF', 'OFF');
  }

  document.addEventListener('click', (e) => {
    const btn = e.target && e.target.closest('#handsfree-btn');
    if (btn) {
      if (assistantOn) stopAssistant(); else startAssistant();
    }
    if (e.target && e.target.closest('#clear-voice-btn')) {
      setBoxValue('voice-heard', '');
      setBoxValue('voice-answer', '');
    }
  });

  setInterval(() => {
    if (!assistantOn || !active || busy || state === 'SPEAKING' || state === 'BLOCKED') return;
    const elapsed = Date.now() - lastActivityAt;
    if (elapsed >= INACTIVE_MS) {
      active = false;
      isSpeakingMic = false;
      recordingChunks = [];
      setState('SLEEP', 'SLEEP — say "Hey"');
    } else {
      const left = Math.max(1, Math.ceil((INACTIVE_MS - elapsed) / 1000));
      updateBadge('LISTENING (' + left + 's)', 'LISTENING');
    }
  }, 400);

  function readTimeDomain(an, buf) {
    an.getByteTimeDomainData(buf);
    let sum = 0, crossings = 0, prev = buf[0] - 128;
    for (let i = 0; i < buf.length; i++) {
      const v = (buf[i] - 128) / 128;
      sum += v * v;
      if ((prev < 0 && v >= 0) || (prev >= 0 && v < 0)) crossings++;
      prev = v;
    }
    return { rms: Math.sqrt(sum / buf.length), zcr: crossings / buf.length };
  }

  function frame() {
    const w = canvas.width = canvas.clientWidth * (window.devicePixelRatio || 1);
    const h = canvas.height = 120 * (window.devicePixelRatio || 1);
    ctx.clearRect(0, 0, w, h);

    let targetAmp = 0.03;
    let targetFreq = 1.0;

    if ((state === 'SPEAKING' || state === 'BLOCKED') && spkAnalyser && spkData) {
      const { rms, zcr } = readTimeDomain(spkAnalyser, spkData);
      targetAmp = Math.min(0.92, 0.14 + rms * 3.6);
      targetFreq = Math.min(2.3, 0.9 + zcr * 4.5);
    } else if (assistantOn && !busy && micAnalyser && micData && (state === 'LISTENING' || state === 'SLEEP')) {
      const { rms, zcr } = readTimeDomain(micAnalyser, micData);
      const baseAmp = state === 'LISTENING' ? 0.11 : 0.05;
      const gain = state === 'LISTENING' ? 4.2 : 2.2;
      targetAmp = Math.min(0.88, baseAmp + rms * gain);
      targetFreq = Math.min(2.1, 0.95 + zcr * 4.0);
    } else if (state === 'THINKING') {
      targetAmp = 0.25 + 0.10 * Math.sin(phase * 1.8);
      targetFreq = 1.3;
    }

    amp += (targetAmp - amp) * 0.24;
    freqScale += (targetFreq - freqScale) * 0.18;
    phase += state === 'OFF' ? 0.015 : (state === 'SLEEP' ? 0.035 : 0.085);

    const cols = GRADIENTS[state] || GRADIENTS.OFF;
    const grad = ctx.createLinearGradient(0, 0, w, 0);
    grad.addColorStop(0, cols[0]);
    grad.addColorStop(0.5, cols[1]);
    grad.addColorStop(1, cols[2]);

    const mid = h / 2;
    const drawWave = (lineWidth, alpha, blur) => {
      ctx.save();
      ctx.beginPath();
      ctx.lineWidth = lineWidth;
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = grad;
      ctx.shadowColor = cols[1];
      ctx.shadowBlur = blur;
      for (let x = 0; x <= w; x += 3) {
        const t = x / w;
        const env = Math.sin(Math.PI * t);
        const y = mid + Math.sin(t * Math.PI * 5 * freqScale - phase) * (h * 0.42 * amp) * env
                      + Math.sin(t * Math.PI * 9 * freqScale + phase * 1.4) * (h * 0.12 * amp) * env;
        if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    };
    drawWave(9, 0.18, 18);
    drawWave(4, 0.45, 10);
    drawWave(2.2, 0.98, 4);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
})();
"""


with gr.Blocks(title="HR/IT Helpdesk") as ui:
    with gr.Tab("Voice"):
        gr.HTML(WAVE_HTML, js_on_load=WAVE_JS)
        with gr.Row():
            handsfree_btn = gr.Button('Start Assistant ("Hey")', variant="primary", elem_id="handsfree-btn")
            voice_choice = gr.Dropdown(TTS_VOICES, value=DEFAULT_VOICE, label="TTS Voice", elem_id="tts-voice")
            clear_btn = gr.Button("Clear", elem_id="clear-voice-btn")
        heard = gr.Textbox(label="Heard", elem_id="voice-heard")
        said = gr.Textbox(label="Answer", elem_id="voice-answer")
        voice_choice.change(None, voice_choice, None, js="(v) => { window.__helpdeskVoice = v; }")
    with gr.Tab("Text"):
        q = gr.Textbox(label="Question")
        a = gr.Textbox(label="Answer")
        q.submit(text_chat, q, a)


api = FastAPI()


@api.post("/api/voice")
async def api_voice(
    audio: UploadFile = File(...),
    mode: str = Form("wake"),
    voice: str = Form(DEFAULT_VOICE),
):
    data = await audio.read()
    return await process_voice_bytes(data, mode, voice)


app = gr.mount_gradio_app(api, ui, path="/", footer_links=[])


if __name__ == "__main__":
    threading.Thread(target=_warmup, daemon=True).start()
    uvicorn.run(app, host=os.getenv("SERVER_NAME", "0.0.0.0"), port=int(os.getenv("PORT", "8000")))
