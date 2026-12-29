import streamlit as st
import streamlit.components.v1 as components
import os
import tempfile
import json
import sqlite3
import urllib.request
import urllib.error
import base64
import io
import pandas as pd
import urllib3
from urllib3.filepost import encode_multipart_formdata
from gtts import gTTS

# ---------- Load API keys from Streamlit Secrets ----------
GROQ_API_KEY = st.secrets["GROQ_API_KEY"].strip()
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"].strip()
DB_PATH = "ca_model.db"

# ==========================================================
# Create the mic component dynamically in Python
# (No need to upload an HTML folder to GitHub)
# ==========================================================
COMPONENT_DIR = os.path.join(tempfile.gettempdir(), "mic_component")
os.makedirs(COMPONENT_DIR, exist_ok=True)
INDEX_HTML_PATH = os.path.join(COMPONENT_DIR, "index.html")

HTML_CODE = r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8" />
<style>
  body {
    margin: 0;
    background: #121214;
    color: #ffffff;
    font-family: 'Segoe UI', Roboto, sans-serif;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    height: 380px;
    border-radius: 16px;
    user-select: none;
  }
  #statusText {
    font-size: 32px;
    color: #9aa0a6;
    margin-bottom: 32px;
    letter-spacing: 0.5px;
  }
  .bars {
    display: flex;
    gap: 14px;
    align-items: center;
    height: 80px;
    margin-bottom: 28px;
  }
  .bar {
    width: 22px;
    height: 32px;
    background: linear-gradient(180deg, #7ab0ff, #3b6ef6);
    border-radius: 12px;
    transition: height 0.08s ease;
  }
  .pill {
    background: #1e2025;
    color: #a8c7fa;
    border: 1px solid #2c2f36;
    padding: 10px 22px;
    border-radius: 999px;
    font-size: 15px;
    margin-bottom: 20px;
    cursor: pointer;
  }
  .mic-btn {
    width: 74px;
    height: 74px;
    border-radius: 50%;
    border: none;
    background: #3b6ef6;
    color: white;
    font-size: 28px;
    cursor: pointer;
    box-shadow: 0 0 24px rgba(59, 110, 246, 0.55);
    transition: transform 0.15s ease, background 0.2s;
  }
  .mic-btn.recording {
    background: #e53935;
    box-shadow: 0 0 24px rgba(229, 57, 53, 0.65);
  }
  .mic-btn:hover {
    transform: scale(1.06);
  }
  .hint {
    color: #6b7280;
    font-size: 13px;
    margin-top: 12px;
  }
</style>
</head>
<body>
  <div id="statusText">Tap Mic to Speak</div>
  <div class="bars">
    <div class="bar" id="b0"></div>
    <div class="bar" id="b1"></div>
    <div class="bar" id="b2"></div>
    <div class="bar" id="b3"></div>
  </div>
  <div class="pill" id="autoPill">✓ Auto listen on</div>
  <button class="mic-btn" id="micBtn" title="Click to speak">🎙️</button>
  <div class="hint">Stops automatically when you finish speaking</div>

<script>
  let mediaRecorder = null;
  let audioChunks = [];
  let audioContext = null;
  let analyser = null;
  let dataArray = null;
  let stream = null;
  let isRecording = false;
  let hasSpoken = false;
  let lastVoiceTime = 0;
  let autoListen = true;
  let animFrameId = null;
  let lastAnswerId = null;

  const statusText = document.getElementById("statusText");
  const micBtn = document.getElementById("micBtn");
  const autoPill = document.getElementById("autoPill");
  const bars = [
    document.getElementById("b0"),
    document.getElementById("b1"),
    document.getElementById("b2"),
    document.getElementById("b3")
  ];

  function sendMessage(type, data = {}) {
    window.parent.postMessage(
      Object.assign({ isStreamlitMessage: true, type: type }, data),
      "*"
    );
  }

  sendMessage("streamlit:componentReady", { apiVersion: 1 });
  sendMessage("streamlit:setFrameHeight", { height: 380 });

  autoPill.addEventListener("click", () => {
    autoListen = !autoListen;
    autoPill.innerText = autoListen ? "✓ Auto listen on" : "Auto listen off";
  });

  micBtn.addEventListener("click", () => {
    if (isRecording) {
      stopRecording();
    } else {
      startRecording();
    }
  });

  async function startRecording() {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioContext = new (window.AudioContext || window.webkitAudioContext)();
      const source = audioContext.createMediaStreamSource(stream);
      analyser = audioContext.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      dataArray = new Uint8Array(analyser.frequencyBinCount);

      audioChunks = [];
      mediaRecorder = new MediaRecorder(stream);
      mediaRecorder.ondataavailable = e => {
        if (e.data.size > 0) audioChunks.push(e.data);
      };
      mediaRecorder.onstop = async () => {
        const mime = mediaRecorder.mimeType || "audio/webm";
        const blob = new Blob(audioChunks, { type: mime });
        const reader = new FileReader();
        reader.onloadend = () => {
          const base64 = reader.result.split(",")[1];
          statusText.innerText = "Processing...";
          sendMessage("streamlit:setComponentValue", {
            value: {
              id: Date.now(),
              audio_base64: base64,
              mime: mime
            },
            dataType: "json"
          });
        };
        reader.readAsDataURL(blob);
        cleanupStream();
      };

      mediaRecorder.start();
      isRecording = true;
      hasSpoken = false;
      lastVoiceTime = Date.now();
      statusText.innerText = "Listening...";
      micBtn.classList.add("recording");
      micBtn.innerText = "⏹";

      monitorVolume();
    } catch (err) {
      statusText.innerText = "Mic Permission Needed";
      console.error(err);
    }
  }

  function monitorVolume() {
    if (!isRecording || !analyser) return;
    analyser.getByteTimeDomainData(dataArray);

    let sum = 0;
    for (let i = 0; i < dataArray.length; i++) {
      const v = (dataArray[i] - 128) / 128;
      sum += v * v;
    }
    const rms = Math.sqrt(sum / dataArray.length);

    const base = 18;
    const maxAdd = 52;
    bars.forEach((bar, idx) => {
      const wave = Math.abs(Math.sin(Date.now() / 220 + idx * 1.1));
      const level = Math.min(1, rms * 10) * (0.65 + 0.35 * wave);
      bar.style.height = (base + level * maxAdd) + "px";
    });

    const now = Date.now();
    if (rms > 0.035) {
      hasSpoken = true;
      lastVoiceTime = now;
    }

    if (hasSpoken && (now - lastVoiceTime > 1500)) {
      stopRecording();
      return;
    }

    animFrameId = requestAnimationFrame(monitorVolume);
  }

  function stopRecording() {
    if (!mediaRecorder) return;
    isRecording = false;
    micBtn.classList.remove("recording");
    micBtn.innerText = "🎙️";
    if (animFrameId) cancelAnimationFrame(animFrameId);
    if (mediaRecorder.state !== "inactive") {
      mediaRecorder.stop();
    }
  }

  function cleanupStream() {
    if (stream) {
      stream.getTracks().forEach(t => t.stop());
      stream = null;
    }
    if (audioContext) {
      audioContext.close();
      audioContext = null;
    }
    analyser = null;
  }

  window.addEventListener("message", (event) => {
    if (!event.data || event.data.type !== "streamlit:render") return;
    const args = event.data.args || {};
    const answerId = args.answer_id;
    const audioB64 = args.answer_audio_b64;

    if (audioB64 && answerId && answerId !== lastAnswerId) {
      lastAnswerId = answerId;
      statusText.innerText = "Answering...";

      const audio = new Audio("data:audio/mp3;base64," + audioB64);
      audio.play().then(() => {
        audio.onended = () => {
          statusText.innerText = autoListen ? "Listening..." : "Tap Mic to Speak";
          if (autoListen) startRecording();
        };
      }).catch(() => {
        if ("speechSynthesis" in window && args.answer_text) {
          const u = new SpeechSynthesisUtterance(args.answer_text);
          u.onend = () => {
            statusText.innerText = autoListen ? "Listening..." : "Tap Mic to Speak";
            if (autoListen) startRecording();
          };
          window.speechSynthesis.speak(u);
        } else {
          statusText.innerText = "Tap Mic to Speak";
        }
      });
    }
  });
</script>
</body>
</html>
"""

with open(INDEX_HTML_PATH, "w", encoding="utf-8") as f:
    f.write(HTML_CODE)

mic_component = components.declare_component(
    "mic_component",
    path=COMPONENT_DIR
)

# ---------- 1. Speech -> Text (Groq) ----------
def speech_to_text(audio_bytes, mime="audio/webm"):
    ext = "webm" if "webm" in mime else "wav"
    body, content_type = encode_multipart_formdata({
        "file": (f"audio.{ext}", audio_bytes, mime),
        "model": "whisper-large-v3-turbo",
        "response_format": "text"
    })
    http = urllib3.PoolManager()
    response = http.request(
        "POST",
        "https://api.groq.com/openai/v1/audio/transcriptions",
        body=body,
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": content_type
        }
    )
    if response.status != 200:
        raise Exception(f"Groq API error {response.status}: {response.data.decode()}")
    return response.data.decode("utf-8").strip()

# ---------- 2. Text -> SQL (Gemini) ----------
def text_to_sql(user_question):
    model_name = "gemini-3.5-flash-lite"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"

    prompt = f"""
You are a SQLite expert. Convert the user question into ONE SQLite SELECT query.

Table: transactions
Columns: InvoiceID, StockCode, Description, Quantity, InvoiceDate, Price,
         Cost, Sales, Profit, Loss, "Customer ID", Country, InvoiceTotal, Year, Month

Rules:
- Output ONLY the SQL query, no markdown, no explanation.
- Quote columns with spaces using double quotes, e.g. "Customer ID".
- Use only SELECT statements.

Question: {user_question}
SQL:
"""

    payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    req = urllib.request.Request(
        url, data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise Exception(f"Gemini API error {e.code}: {e.read().decode('utf-8')}")

    sql = data["candidates"][0]["content"]["parts"][0]["text"]
    return sql.replace("```sql", "").replace("```", "").strip()

# ---------- 3. Run SQL on SQLite ----------
def run_sql(sql):
    if not sql.strip().lower().startswith("select"):
        raise ValueError("Only SELECT queries are allowed.")
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(sql, conn)
    conn.close()
    return df

# ---------- 4. Text -> Speech Base64 (hidden playback) ----------
def text_to_speech_b64(text):
    tts = gTTS(text=text, lang="en")
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

# ==========================================
# SESSION STATE
# ==========================================
if "last_audio_id" not in st.session_state:
    st.session_state.last_audio_id = None
if "answer_audio_b64" not in st.session_state:
    st.session_state.answer_audio_b64 = None
if "answer_text" not in st.session_state:
    st.session_state.answer_text = ""
if "answer_id" not in st.session_state:
    st.session_state.answer_id = 0
if "question" not in st.session_state:
    st.session_state.question = ""
if "sql" not in st.session_state:
    st.session_state.sql = ""
if "df" not in st.session_state:
    st.session_state.df = None
if "error" not in st.session_state:
    st.session_state.error = None

# ==========================================
# STREAMLIT UI
# ==========================================
st.set_page_config(page_title="CA Voice Assistant", layout="centered")
st.title("🎙️ CA Voice Assistant")

result = mic_component(
    answer_audio_b64=st.session_state.answer_audio_b64,
    answer_id=st.session_state.answer_id,
    answer_text=st.session_state.answer_text,
    key="mic_ui",
    default=None
)

if result and result.get("id") != st.session_state.last_audio_id:
    st.session_state.last_audio_id = result["id"]
    st.session_state.error = None

    try:
        audio_bytes = base64.b64decode(result["audio_base64"])
        mime = result.get("mime", "audio/webm")

        question = speech_to_text(audio_bytes, mime)
        sql = text_to_sql(question)
        df = run_sql(sql)

        if df.empty:
            answer_text = "No records found for your question."
        else:
            answer_text = "The result is: " + df.head(3).to_string(index=False)

        audio_b64 = text_to_speech_b64(answer_text)

        st.session_state.question = question
        st.session_state.sql = sql
        st.session_state.df = df
        st.session_state.answer_text = answer_text
        st.session_state.answer_audio_b64 = audio_b64
        st.session_state.answer_id += 1

        st.rerun()

    except Exception as e:
        st.session_state.error = str(e)
        st.rerun()

if st.session_state.error:
    st.error(f"An error occurred: {st.session_state.error}")

if st.session_state.question:
    st.markdown("### 🗣️ You asked:")
    st.info(st.session_state.question)

if st.session_state.answer_text:
    st.markdown("### 🔊 Answer:")
    st.success(st.session_state.answer_text)

if st.session_state.sql:
    with st.expander("View Generated SQL"):
        st.code(st.session_state.sql, language="sql")

if st.session_state.df is not None:
    st.markdown("### 📊 Query Result")
    st.dataframe(st.session_state.df)
