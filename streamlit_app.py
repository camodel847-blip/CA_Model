import streamlit as st
import streamlit.components.v1 as components
import os
import tempfile
import json
import re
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
# Versioned component dir to avoid browser cache issues
# ==========================================================
COMPONENT_NAME = "mic_agent_v4"
COMPONENT_DIR = os.path.join(tempfile.gettempdir(), COMPONENT_NAME)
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
    height: 300px;
    border-radius: 16px;
    user-select: none;
  }
  #statusText {
    font-size: 30px;
    color: #9aa0a6;
    margin-bottom: 28px;
    letter-spacing: 0.5px;
    text-align: center;
  }
  .bars {
    display: flex;
    gap: 14px;
    align-items: center;
    height: 80px;
    margin-bottom: 24px;
  }
  .bar {
    width: 22px;
    height: 32px;
    background: linear-gradient(180deg, #7ab0ff, #3b6ef6);
    border-radius: 12px;
    transition: height 0.08s ease;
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
  <button class="mic-btn" id="micBtn" title="Click to speak">🎙️</button>
  <div class="hint">Say "stop" or tap mic to pause</div>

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
  let backendPaused = false;
  let animFrameId = null;
  let lastAnswerId = null;

  const statusText = document.getElementById("statusText");
  const micBtn = document.getElementById("micBtn");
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
  sendMessage("streamlit:setFrameHeight", { height: 300 });

  micBtn.addEventListener("click", () => {
    if (isRecording) {
      stopRecording();
    } else {
      // Manual mic click resumes listening
      backendPaused = false;
      autoListen = true;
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
          statusText.innerText = "Thinking...";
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
    if (rms > 0.03) {
      hasSpoken = true;
      lastVoiceTime = now;
    }

    // Auto-stop after ~1.4s of silence
    if (hasSpoken && (now - lastVoiceTime > 1400)) {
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
    const listenState = args.listen_state || "active";

    if (listenState === "paused") {
      backendPaused = true;
      autoListen = false;
      if (!isRecording) {
        statusText.innerText = "Paused (Tap Mic)";
      }
    } else if (listenState === "active") {
      backendPaused = false;
    }

    if (audioB64 && answerId && answerId !== lastAnswerId) {
      lastAnswerId = answerId;
      statusText.innerText = "Speaking...";

      const audio = new Audio("data:audio/mp3;base64," + audioB64);
      audio.play().then(() => {
        audio.onended = () => {
          if (!backendPaused && autoListen) {
            statusText.innerText = "Listening...";
            startRecording();
          } else {
            statusText.innerText = "Paused (Tap Mic)";
          }
        };
      }).catch(() => {
        if ("speechSynthesis" in window && args.answer_text) {
          const u = new SpeechSynthesisUtterance(args.answer_text);
          u.onend = () => {
            if (!backendPaused && autoListen) {
              statusText.innerText = "Listening...";
              startRecording();
            } else {
              statusText.innerText = "Paused (Tap Mic)";
            }
          };
          window.speechSynthesis.speak(u);
        } else {
          statusText.innerText = backendPaused ? "Paused (Tap Mic)" : "Tap Mic to Speak";
        }
      });
    } else if (!backendPaused && !isRecording && statusText.innerText === "Paused (Tap Mic)") {
      statusText.innerText = "Tap Mic to Speak";
    }
  });
</script>
</body>
</html>
"""

with open(INDEX_HTML_PATH, "w", encoding="utf-8") as f:
    f.write(HTML_CODE)

mic_component = components.declare_component(
    COMPONENT_NAME,
    path=COMPONENT_DIR
)

# ==========================================================
# 1. Speech -> Text (Groq Whisper)
# ==========================================================
def speech_to_text(audio_bytes, mime="audio/webm"):
    ext = "webm" if "webm" in mime else "wav"
    body, content_type = encode_multipart_formdata({
        "file": (f"audio.{ext}", audio_bytes, mime),
        "model": "whisper-large-v3-turbo",
        "language": "en",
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

# ==========================================================
# 2. Gemini API Helper
# ==========================================================
def call_gemini(prompt, json_mode=False):
    model_name = "gemini-3.5-flash-lite"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"

    generation_config = {}
    if json_mode:
        generation_config["responseMimeType"] = "application/json"

    body = {
        "contents": [{"parts": [{"text": prompt}]}]
    }
    if generation_config:
        body["generationConfig"] = generation_config

    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise Exception(f"Gemini API error {e.code}: {e.read().decode('utf-8')}")

    text = data["candidates"][0]["content"]["parts"][0]["text"]
    text = text.replace("```json", "").replace("```sql", "").replace("```", "").strip()
    return text

# ==========================================================
# 3. Dynamic DB Schema
# ==========================================================
def get_db_schema():
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("PRAGMA table_info(transactions)")
        cols = cur.fetchall()
        conn.close()
        if cols:
            return ", ".join([f'"{c[1]}" ({c[2]})' for c in cols])
    except Exception:
        pass
    return (
        'InvoiceID, StockCode, Description, Quantity, InvoiceDate, Price, '
        'Cost, Sales, Profit, Loss, "Customer ID", Country, InvoiceTotal, Year, Month'
    )

# ==========================================================
# 4. Step 1: Intent Router + SQL Generator
# ==========================================================
def route_and_generate_sql(user_question, history):
    schema = get_db_schema()
    history_text = "\n".join([f"{m['role']}: {m['content']}" for m in history[-5:]])

    prompt = f"""
You are "CA Assist", a friendly, expert Chartered Accountant AI voice assistant.
You are connected to a SQLite database table named `transactions`.

Exact database columns:
{schema}

Conversation history:
{history_text}

Current user message: "{user_question}"

Classify the user's intent into ONE of these:
1. "stop" — if user wants to stop, pause, quit, exit, cancel, bye, shut up, or stop listening.
2. "chat" — greetings (hello, hi, how are you), asking who you are, what you can do, general accounting/tax/CA advice that does NOT need querying the database.
3. "sql" — asking about actual numbers/data in the database: sales, revenue, profit, loss, quantity, cost, customers, countries, invoices, year, month, stock codes, top products, totals, averages, comparisons, etc.

Return STRICT JSON only (no markdown):
{{
  "intent": "stop" | "chat" | "sql",
  "reply": "Natural conversational spoken answer if intent is chat or stop; empty string if sql",
  "sql": "One valid SQLite SELECT query if intent is sql; empty string otherwise"
}}

Rules for SQL:
- Only SELECT statements.
- Use exact column names from the schema above.
- Quote "Customer ID" with double quotes because of the space.
- Use SUM(Sales) for total sales/revenue, SUM(Profit) for total profit, SUM(Loss) for total loss.
- Filter by Year and Month using numbers (Year = 2010, Month = 5).
- Never invent column names.
"""
    raw = call_gemini(prompt, json_mode=True)
    try:
        parsed = json.loads(raw)
    except Exception:
        # Fallback if JSON parsing fails
        parsed = {"intent": "chat", "reply": raw, "sql": ""}
    return parsed

# ==========================================================
# 5. Step 2: Run SQL + Self-Heal
# ==========================================================
def run_sql(sql):
    sql = sql.strip()
    if not sql.lower().startswith("select"):
        raise ValueError("Only SELECT queries are allowed.")
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(sql, conn)
    conn.close()
    return df

def execute_with_retry(user_question, sql):
    try:
        return run_sql(sql), sql, None
    except Exception as first_err:
        # Ask Gemini to fix the SQL
        schema = get_db_schema()
        fix_prompt = f"""
The user asked: "{user_question}"
The SQLite query failed with error: {first_err}
The previous SQL was:
{sql}

Table: transactions
Columns: {schema}

Return ONLY a corrected SQLite SELECT query, no markdown, no explanation.
"""
        fixed_sql = call_gemini(fix_prompt).strip()
        fixed_sql = fixed_sql.replace("```sql", "").replace("```", "").strip()
        df = run_sql(fixed_sql)
        return df, fixed_sql, str(first_err)

# ==========================================================
# 6. Step 3: Summarize Query Result into Natural Speech
# ==========================================================
def summarize_result(user_question, sql, df):
    if df.empty:
        return "I checked the database, but no matching records were found for that question."

    records_preview = df.head(15).to_dict(orient="records")
    prompt = f"""
You are "CA Assist", a friendly Chartered Accountant voice assistant.
The user asked: "{user_question}"
SQL executed: {sql}
Query result (up to 15 rows): {json.dumps(records_preview, default=str)}

Write a short, natural, conversational spoken answer in 1 to 3 sentences.
- Speak like a real AI voice assistant (not a table dump).
- Include the key numbers clearly (e.g., total sales, profit, loss, year, country).
- Do not mention SQL or columns unless necessary.
- Do not use markdown, bullets, or raw JSON.
- If there are many rows, summarize the top insights.
"""
    summary = call_gemini(prompt)
    return summary.strip()

# ==========================================================
# 7. Text -> Speech Base64
# ==========================================================
def text_to_speech_b64(text):
    tts = gTTS(text=text, lang="en")
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

# ==========================================================
# SESSION STATE
# ==========================================================
defaults = {
    "last_audio_id": None,
    "answer_audio_b64": None,
    "answer_text": "",
    "answer_id": 0,
    "question": "",
    "sql": "",
    "df": None,
    "error": None,
    "history": [],
    "listen_state": "active"
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ==========================================================
# STREAMLIT UI
# ==========================================================
st.set_page_config(page_title="CA Voice Assistant", layout="centered")
st.title("🎙️ CA Voice Assistant")

result = mic_component(
    answer_audio_b64=st.session_state.answer_audio_b64,
    answer_id=st.session_state.answer_id,
    answer_text=st.session_state.answer_text,
    listen_state=st.session_state.listen_state,
    key=COMPONENT_NAME,
    default=None
)

if result and result.get("id") != st.session_state.last_audio_id:
    st.session_state.last_audio_id = result["id"]
    st.session_state.error = None

    try:
        audio_bytes = base64.b64decode(result["audio_base64"])
        mime = result.get("mime", "audio/webm")

        question = speech_to_text(audio_bytes, mime)
        if not question:
            raise ValueError("Could not hear anything. Please try again.")

        st.session_state.question = question

        # Route intent
        routed = route_and_generate_sql(question, st.session_state.history)
        intent = routed.get("intent", "chat")
        reply = routed.get("reply", "")
        sql = routed.get("sql", "")

        # Hard stop keywords safeguard
        stop_words = ["stop", "pause", "cancel", "quit", "exit", "bye", "shut up", "stop listening"]
        if intent == "stop" or any(w == question.lower().strip().strip(".!?") for w in stop_words):
            answer_text = reply or "Okay, I have stopped listening. Tap the microphone whenever you need me."
            st.session_state.listen_state = "paused"
            st.session_state.sql = ""
            st.session_state.df = None

        elif intent == "sql" and sql:
            st.session_state.listen_state = "active"
            df, final_sql, old_err = execute_with_retry(question, sql)
            answer_text = summarize_result(question, final_sql, df)
            st.session_state.sql = final_sql
            st.session_state.df = df

        else:
            # Chat / greetings / general CA advice
            st.session_state.listen_state = "active"
            answer_text = reply or "Hello! I am your CA voice assistant. You can ask me about sales, profit, loss, or customers."
            st.session_state.sql = ""
            st.session_state.df = None

        # Save conversation history
        st.session_state.history.append({"role": "user", "content": question})
        st.session_state.history.append({"role": "assistant", "content": answer_text})

        audio_b64 = text_to_speech_b64(answer_text)

        st.session_state.answer_text = answer_text
        st.session_state.answer_audio_b64 = audio_b64
        st.session_state.answer_id += 1

        st.rerun()

    except Exception as e:
        st.session_state.error = str(e)
        st.rerun()

# ---------- Display conversation & results ----------
if st.session_state.error:
    st.error(f"An error occurred: {st.session_state.error}")

if st.session_state.question:
    st.markdown("### 🗣️ You asked:")
    st.info(st.session_state.question)

if st.session_state.answer_text:
    st.markdown("### 🔊 Assistant Answer:")
    st.success(st.session_state.answer_text)

if st.session_state.sql:
    with st.expander("View Generated SQL"):
        st.code(st.session_state.sql, language="sql")

if st.session_state.df is not None:
    st.markdown("### 📊 Query Result")
    st.dataframe(st.session_state.df)

# Show history at bottom
if st.session_state.history:
    with st.expander("Conversation History"):
        for msg in st.session_state.history[-10:]:
            if msg["role"] == "user":
                st.markdown(f"**You:** {msg['content']}")
            else:
                st.markdown(f"**CA Assist:** {msg['content']}")
