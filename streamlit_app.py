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
import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
COMPONENT_NAME = "mic_agent_v6"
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
    font-size: 28px;
    color: #9aa0a6;
    margin-bottom: 26px;
    letter-spacing: 0.5px;
    text-align: center;
    padding: 0 12px;
  }
  .bars {
    display: flex;
    gap: 14px;
    align-items: center;
    height: 80px;
    margin-bottom: 22px;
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
    transition: transform 0.15s ease, background 0.2s, opacity 0.2s;
  }
  .mic-btn.recording {
    background: #e53935;
    box-shadow: 0 0 24px rgba(229, 57, 53, 0.65);
  }
  .mic-btn.speaking {
    background: #8e24aa;
    box-shadow: 0 0 24px rgba(142, 36, 170, 0.65);
  }
  .mic-btn.processing {
    background: #fb8c00;
    box-shadow: 0 0 24px rgba(251, 140, 0, 0.55);
  }
  .mic-btn:disabled {
    opacity: 0.55;
    cursor: not-allowed;
    transform: none;
  }
  .mic-btn:hover:not(:disabled) {
    transform: scale(1.06);
  }
  .hint {
    color: #6b7280;
    font-size: 13px;
    margin-top: 12px;
    text-align: center;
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
  <div class="hint" id="hintText">Tap mic to ask a question</div>

<script>
  let mode = "idle"; // idle | recording | processing | speaking
  let mediaRecorder = null;
  let audioChunks = [];
  let audioContext = null;
  let analyser = null;
  let dataArray = null;
  let stream = null;
  let hasSpoken = false;
  let lastVoiceTime = 0;
  let animFrameId = null;
  let currentAudio = null;
  let lastAnswerId = null;
  let lastGreetingId = null;
  let initialized = false;

  const statusText = document.getElementById("statusText");
  const micBtn = document.getElementById("micBtn");
  const hintText = document.getElementById("hintText");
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

  function updateUI() {
    micBtn.classList.remove("recording", "speaking", "processing");

    if (mode === "idle") {
      micBtn.disabled = false;
      micBtn.innerText = "🎙️";
      micBtn.title = "Click to speak";
      statusText.innerText = "Tap Mic to Speak";
      hintText.innerText = "Tap mic to ask a question";
      resetBars();
    } else if (mode === "recording") {
      micBtn.disabled = false;
      micBtn.classList.add("recording");
      micBtn.innerText = "⏹";
      micBtn.title = "Click to stop recording";
      statusText.innerText = "Listening...";
      hintText.innerText = "Speak now — stops automatically when you pause";
    } else if (mode === "processing") {
      micBtn.disabled = true;
      micBtn.classList.add("processing");
      micBtn.innerText = "⏳";
      micBtn.title = "Thinking...";
      statusText.innerText = "Thinking...";
      hintText.innerText = "Please wait while I prepare your answer";
      resetBars();
    } else if (mode === "speaking") {
      micBtn.disabled = false;
      micBtn.classList.add("speaking");
      micBtn.innerText = "⏹";
      micBtn.title = "Click to stop AI speech";
      statusText.innerText = "Speaking...";
      hintText.innerText = "Tap button to stop speech, then tap again to speak";
    }
  }

  function resetBars() {
    bars.forEach((b) => {
      b.style.height = "28px";
      b.style.opacity = "0.35";
    });
  }

  setInterval(() => {
    if (mode === "speaking") {
      bars.forEach((bar, idx) => {
        const h = 22 + Math.abs(Math.sin(Date.now() / 180 + idx * 1.2)) * 44;
        bar.style.height = h + "px";
        bar.style.opacity = "1";
      });
    }
  }, 80);

  micBtn.addEventListener("click", () => {
    if (mode === "recording") {
      stopRecording();
    } else if (mode === "speaking") {
      stopCurrentAudio();
      mode = "idle";
      updateUI();
      statusText.innerText = "Stopped. Tap Mic to Speak";
    } else if (mode === "idle") {
      startRecording();
    }
  });

  function stopCurrentAudio() {
    if (currentAudio) {
      try {
        currentAudio.pause();
        currentAudio.currentTime = 0;
      } catch (e) {}
      currentAudio = null;
    }
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  }

  async function startRecording() {
    if (mode !== "idle") return;
    stopCurrentAudio();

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
          mode = "processing";
          updateUI();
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
      mode = "recording";
      hasSpoken = false;
      lastVoiceTime = Date.now();
      updateUI();
      monitorVolume();
    } catch (err) {
      mode = "idle";
      updateUI();
      statusText.innerText = "Mic Permission Needed";
      console.error(err);
    }
  }

  function monitorVolume() {
    if (mode !== "recording" || !analyser) return;
    analyser.getByteTimeDomainData(dataArray);

    let sum = 0;
    for (let i = 0; i < dataArray.length; i++) {
      const v = (dataArray[i] - 128) / 128;
      sum += v * v;
    }
    const rms = Math.sqrt(sum / dataArray.length);

    const base = 18;
    const maxAdd = 50;
    bars.forEach((bar, idx) => {
      const wave = Math.abs(Math.sin(Date.now() / 220 + idx * 1.1));
      const level = Math.min(1, rms * 10) * (0.65 + 0.35 * wave);
      bar.style.height = (base + level * maxAdd) + "px";
      bar.style.opacity = "1";
    });

    const now = Date.now();
    if (rms > 0.03) {
      hasSpoken = true;
      lastVoiceTime = now;
    }
    if (hasSpoken && (now - lastVoiceTime > 1400)) {
      stopRecording();
      return;
    }
    animFrameId = requestAnimationFrame(monitorVolume);
  }

  function stopRecording() {
    if (!mediaRecorder || mode !== "recording") return;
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

  function playAnswer(audioB64, answerText) {
    stopCurrentAudio();
    mode = "speaking";
    updateUI();

    currentAudio = new Audio("data:audio/mp3;base64," + audioB64);
    currentAudio.onended = () => {
      currentAudio = null;
      if (mode === "speaking") {
        mode = "idle";
        updateUI();
      }
    };
    currentAudio.onerror = () => fallbackSpeech(answerText);
    currentAudio.play().catch(() => fallbackSpeech(answerText));
  }

  function fallbackSpeech(answerText) {
    if ("speechSynthesis" in window && answerText) {
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(answerText);
      u.onend = () => {
        if (mode === "speaking") {
          mode = "idle";
          updateUI();
        }
      };
      u.onerror = () => {
        if (mode === "speaking") {
          mode = "idle";
          updateUI();
        }
      };
      window.speechSynthesis.speak(u);
    } else {
      mode = "idle";
      updateUI();
    }
  }

  window.addEventListener("message", (event) => {
    if (!event.data || event.data.type !== "streamlit:render") return;
    const args = event.data.args || {};
    const answerId = args.answer_id;
    const audioB64 = args.answer_audio_b64;
    const answerText = args.answer_text;
    const greetingId = args.greeting_id || 0;
    const greetingAudio = args.greeting_audio_b64 || "";

    if (!initialized) {
      initialized = true;
      lastAnswerId = answerId || 0;
      lastGreetingId = greetingId;
      if (greetingAudio && greetingId > 0) {
        playAnswer(greetingAudio, "Hello! I am CA Assist. How can I help you?");
      }
      return;
    }

    if (greetingId > lastGreetingId && greetingAudio) {
      lastGreetingId = greetingId;
      playAnswer(greetingAudio, "Hello! I am CA Assist. How can I help you?");
      return;
    }

    if (audioB64 && typeof answerId === "number" && answerId > lastAnswerId) {
      lastAnswerId = answerId;
      playAnswer(audioB64, answerText);
    }
  });

  updateUI();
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

    body = {"contents": [{"parts": [{"text": prompt}]}]}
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
# 4. Step 1: Intent Router + SQL + Chart Detection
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
3. "sql" — asking about actual numbers/data in the database without asking for a graph.
4. "chart" — asking to plot/draw/graph/show a bar chart, histogram, box plot, line chart, or distribution from the database.

Return STRICT JSON only (no markdown):
{{
  "intent": "stop" | "chat" | "sql" | "chart",
  "reply": "Natural conversational spoken answer if intent is chat or stop; empty string otherwise",
  "sql": "One valid SQLite SELECT query if intent is sql or chart; empty string otherwise",
  "chart_type": "bar" | "histogram" | "box" | "line" | "none",
  "x_col": "Column name for X axis if applicable, else empty",
  "y_col": "Column name for Y axis / values if applicable, else empty",
  "chart_title": "Short title for the chart"
}}

Rules for SQL:
- Only SELECT statements.
- Use exact column names from the schema above.
- Quote "Customer ID" with double quotes because of the space.
- Use SUM(Sales) for total sales/revenue, SUM(Profit) for total profit, SUM(Loss) for total loss.
- Filter by Year and Month using numbers (Year = 2010, Month = 5).
- Never invent column names.
- For bar charts, group by category and order descending where useful.
"""
    raw = call_gemini(prompt, json_mode=True)
    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = {
            "intent": "chat",
            "reply": raw,
            "sql": "",
            "chart_type": "none",
            "x_col": "",
            "y_col": "",
            "chart_title": ""
        }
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
# 6. NumPy Statistical Analysis Helper
# ==========================================================
def numpy_stats_summary(df):
    """Use NumPy to deterministically compute sum, mean, min, max on numeric columns."""
    stats = {}
    if df is None or df.empty:
        return stats

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols[:6]:
        arr = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=float)
        if arr.size > 0:
            stats[col] = {
                "sum": float(np.sum(arr)),
                "mean": float(np.mean(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "count": int(arr.size),
                "std": float(np.std(arr))
            }
    return stats

# ==========================================================
# 7. Matplotlib Chart Generator
# ==========================================================
def generate_chart(df, chart_type, x_col, y_col, title):
    """Return a Matplotlib figure for bar / histogram / box / line."""
    if df is None or df.empty:
        return None

    chart_type = (chart_type or "none").lower()
    if chart_type not in ["bar", "histogram", "box", "line"]:
        return None

    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if y_col and y_col in df.columns:
        y = y_col
    elif numeric_cols:
        y = numeric_cols[0]
    else:
        return None

    if x_col and x_col in df.columns:
        x = x_col
    else:
        non_numeric = [c for c in df.columns if c not in numeric_cols]
        x = non_numeric[0] if non_numeric else None

    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_facecolor("#121214")
    ax.set_facecolor("#121214")
    ax.tick_params(colors="#d1d5db")
    for spine in ax.spines.values():
        spine.set_color("#374151")
    ax.yaxis.label.set_color("#e5e7eb")
    ax.xaxis.label.set_color("#e5e7eb")
    ax.title.set_color("#ffffff")

    try:
        if chart_type == "bar":
            if x and x != y:
                vals = df[[x, y]].copy()
                vals[y] = pd.to_numeric(vals[y], errors="coerce")
                vals = vals.dropna()
                agg = vals.groupby(x)[y].sum().sort_values(ascending=False).head(15)
                ax.bar([str(i) for i in agg.index], agg.to_numpy(), color="#4f86f7")
                ax.set_xlabel(x)
                ax.set_ylabel(y)
                plt.xticks(rotation=35, ha="right")
            else:
                vals = pd.to_numeric(df[y], errors="coerce").dropna().head(30)
                ax.bar(range(len(vals)), vals.to_numpy(), color="#4f86f7")
                ax.set_ylabel(y)

        elif chart_type == "histogram":
            arr = pd.to_numeric(df[y], errors="coerce").dropna().to_numpy(dtype=float)
            ax.hist(arr, bins=20, color="#60a5fa", edgecolor="#121214")
            ax.set_xlabel(y)
            ax.set_ylabel("Frequency")

        elif chart_type == "box":
            if x and x != y and df[x].nunique() <= 10:
                groups = []
                labels = []
                tmp = df[[x, y]].copy()
                tmp[y] = pd.to_numeric(tmp[y], errors="coerce")
                tmp = tmp.dropna()
                for label, grp in tmp.groupby(x):
                    groups.append(grp[y].to_numpy(dtype=float))
                    labels.append(str(label))
                if groups:
                    try:
                        ax.boxplot(groups, tick_labels=labels, patch_artist=True)
                    except TypeError:
                        ax.boxplot(groups, labels=labels, patch_artist=True)
                    ax.set_xlabel(x)
                    ax.set_ylabel(y)
                    plt.xticks(rotation=25)
                else:
                    arr = pd.to_numeric(df[y], errors="coerce").dropna().to_numpy(dtype=float)
                    ax.boxplot(arr, patch_artist=True)
                    ax.set_ylabel(y)
            else:
                arr = pd.to_numeric(df[y], errors="coerce").dropna().to_numpy(dtype=float)
                ax.boxplot(arr, patch_artist=True)
                ax.set_ylabel(y)

        elif chart_type == "line":
            if x and x != y:
                tmp = df[[x, y]].copy()
                tmp[y] = pd.to_numeric(tmp[y], errors="coerce")
                tmp = tmp.dropna().head(100)
                ax.plot(tmp[x].astype(str), tmp[y].to_numpy(), marker="o", color="#34d399")
                ax.set_xlabel(x)
                ax.set_ylabel(y)
                plt.xticks(rotation=35, ha="right")
            else:
                arr = pd.to_numeric(df[y], errors="coerce").dropna().head(100).to_numpy()
                ax.plot(range(len(arr)), arr, marker="o", color="#34d399")
                ax.set_ylabel(y)

        ax.set_title(title or f"{chart_type.title()} of {y}")
        fig.tight_layout()
        return fig
    except Exception:
        plt.close(fig)
        return None

# ==========================================================
# 8. Step 3: Summarize Query Result into Natural Speech
# ==========================================================
def summarize_result(user_question, sql, df, np_stats, chart_type="none"):
    if df.empty:
        return "I checked the database, but no matching records were found for that question."

    records_preview = df.head(15).to_dict(orient="records")
    stats_text = json.dumps(np_stats, default=str)

    chart_note = ""
    if chart_type and chart_type != "none":
        chart_note = f"Also tell the user that the {chart_type} chart has been generated and displayed on screen."

    prompt = f"""
You are "CA Assist", a friendly Chartered Accountant voice assistant.
The user asked: "{user_question}"
SQL executed: {sql}
Query result (up to 15 rows): {json.dumps(records_preview, default=str)}
NumPy computed statistics: {stats_text}

{chart_note}

Write a short, natural, conversational spoken answer in 1 to 3 sentences.
- Speak like a real AI voice assistant (not a table dump).
- Include the key numbers clearly (total sums, averages, min, max where helpful).
- Do not mention SQL or raw JSON.
- Do not use markdown, bullets, or code blocks.
- If there are many rows, summarize the top insights.
"""
    summary = call_gemini(prompt)
    return summary.strip()

# ==========================================================
# 9. Text -> Speech Base64
# ==========================================================
def text_to_speech_b64(text):
    tts = gTTS(text=text, lang="en")
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

# ==========================================================
# 10. Greeting Helper
# ==========================================================
def build_greeting():
    hour = datetime.datetime.now().hour
    if hour < 12:
        part = "Good morning"
    elif hour < 18:
        part = "Good afternoon"
    else:
        part = "Good evening"
    return (
        f"Hello! {part}. I am CA Assist, your Chartered Accountant voice assistant. "
        "Ask me about sales, profit, loss, customers, or say 'show me a bar chart of top countries by sales'."
    )

# ==========================================================
# SESSION STATE & CHAT MANAGEMENT
# ==========================================================
def create_new_chat():
    greeting = build_greeting()
    try:
        greeting_audio = text_to_speech_b64(greeting)
    except Exception:
        greeting_audio = ""

    chat_id = str(datetime.datetime.now().timestamp())
    chat = {
        "id": chat_id,
        "title": "New CA Chat",
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "messages": [
            {"role": "assistant", "content": greeting}
        ]
    }
    st.session_state.chats.insert(0, chat)
    st.session_state.active_chat_id = chat_id
    st.session_state.greeting_id = st.session_state.get("greeting_id", 0) + 1
    st.session_state.greeting_audio_b64 = greeting_audio
    st.session_state.question = ""
    st.session_state.answer_text = ""
    st.session_state.answer_audio_b64 = None
    st.session_state.sql = ""
    st.session_state.df = None
    st.session_state.chart_type = "none"
    st.session_state.x_col = ""
    st.session_state.y_col = ""
    st.session_state.chart_title = ""
    st.session_state.error = None
    st.session_state.last_audio_id = None


if "chats" not in st.session_state:
    st.session_state.chats = []
if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = None
if "last_audio_id" not in st.session_state:
    st.session_state.last_audio_id = None
if "answer_audio_b64" not in st.session_state:
    st.session_state.answer_audio_b64 = None
if "answer_text" not in st.session_state:
    st.session_state.answer_text = ""
if "answer_id" not in st.session_state:
    st.session_state.answer_id = 0
if "greeting_id" not in st.session_state:
    st.session_state.greeting_id = 0
if "greeting_audio_b64" not in st.session_state:
    st.session_state.greeting_audio_b64 = ""
if "question" not in st.session_state:
    st.session_state.question = ""
if "sql" not in st.session_state:
    st.session_state.sql = ""
if "df" not in st.session_state:
    st.session_state.df = None
if "chart_type" not in st.session_state:
    st.session_state.chart_type = "none"
if "x_col" not in st.session_state:
    st.session_state.x_col = ""
if "y_col" not in st.session_state:
    st.session_state.y_col = ""
if "chart_title" not in st.session_state:
    st.session_state.chart_title = ""
if "error" not in st.session_state:
    st.session_state.error = None

# First open: create initial chat with greeting
if not st.session_state.chats:
    create_new_chat()


def get_active_chat():
    for c in st.session_state.chats:
        if c["id"] == st.session_state.active_chat_id:
            return c
    return st.session_state.chats[0]


# Get the currently active chat safely
active_chat = get_active_chat()

# ==========================================================
# STREAMLIT UI
# ==========================================================
st.set_page_config(page_title="CA Voice Assistant", layout="wide")

# Optional styling: make sidebar New / chat buttons look clean like Claude
st.markdown(
    """
    <style>
    section[data-testid="stSidebar"] button[kind="secondary"] {
        background-color: #26272b !important;
        color: #f3f4f6 !important;
        border: 1px solid #373a40 !important;
        border-radius: 10px !important;
        text-align: left !important;
        justify-content: flex-start !important;
        font-weight: 500 !important;
        padding: 8px 12px !important;
    }
    section[data-testid="stSidebar"] button[kind="secondary"]:hover {
        background-color: #34363c !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------- Top Bar: Title Only ----------
st.markdown(
    """
    <div style="display:flex;align-items:center;gap:10px;padding-top:6px;">
        <span style="font-size:30px;">✨</span>
        <span style="font-size:30px;font-family:Georgia,serif;color:#e5e7eb;">Evening thoughts — CA Assist</span>
    </div>
    """,
    unsafe_allow_html=True
)

# ---------- Sidebar: Header + New Button + Chat History ----------
with st.sidebar:
    st.markdown("### ✨ CA Assist")

    if st.button("＋ New", use_container_width=True, key="new_chat_sidebar"):
        create_new_chat()
        st.rerun()

    st.markdown("#### 🗂️ Chat History")
    for chat in st.session_state.chats:
        label = f"{chat['title']} ({chat['created_at'][-5:]})"
        if chat["id"] == st.session_state.active_chat_id:
            label = "🟢 " + label
        if st.button(label, key=f"chat_{chat['id']}", use_container_width=True):
            st.session_state.active_chat_id = chat["id"]
            st.rerun()

# ---------- Main Layout ----------
left_col, right_col = st.columns([1.1, 1.6])

with left_col:
    st.markdown("### 🎙️ Voice Control")
    result = mic_component(
        answer_audio_b64=st.session_state.answer_audio_b64,
        answer_id=st.session_state.answer_id,
        answer_text=st.session_state.answer_text,
        greeting_id=st.session_state.greeting_id,
        greeting_audio_b64=st.session_state.greeting_audio_b64,
        key=COMPONENT_NAME,
        default=None
    )

    if st.session_state.error:
        st.error(f"An error occurred: {st.session_state.error}")

    if st.session_state.sql:
        with st.expander("View Generated SQL"):
            st.code(st.session_state.sql, language="sql")

with right_col:
    st.markdown("### 💬 Conversation")

    for msg in active_chat["messages"]:
        if msg["role"] == "user":
            st.chat_message("user").write(msg["content"])
        else:
            st.chat_message("assistant", avatar="✨").write(msg["content"])

    if st.session_state.df is not None:
        st.markdown("### 📊 Query Result")
        st.dataframe(st.session_state.df, use_container_width=True)

        if st.session_state.chart_type and st.session_state.chart_type != "none":
            fig = generate_chart(
                st.session_state.df,
                st.session_state.chart_type,
                st.session_state.x_col,
                st.session_state.y_col,
                st.session_state.chart_title
            )
            if fig is not None:
                st.markdown(f"### 📈 {st.session_state.chart_title or 'Chart'}")
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.warning("Could not generate the requested chart from this result.")

# ---------- Handle incoming voice result ----------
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

        history_for_llm = [
            {"role": m["role"], "content": m["content"]}
            for m in active_chat["messages"]
        ]

        routed = route_and_generate_sql(question, history_for_llm)
        intent = routed.get("intent", "chat")
        reply = routed.get("reply", "")
        sql = routed.get("sql", "")
        chart_type = routed.get("chart_type", "none")
        x_col = routed.get("x_col", "")
        y_col = routed.get("y_col", "")
        chart_title = routed.get("chart_title", "")

        stop_words = ["stop", "pause", "cancel", "quit", "exit", "bye", "shut up", "stop listening"]

        if intent == "stop" or any(w == question.lower().strip().strip(".!?") for w in stop_words):
            answer_text = reply or "Okay, I have stopped. Tap the microphone whenever you need me."
            st.session_state.sql = ""
            st.session_state.df = None
            st.session_state.chart_type = "none"

        elif intent in ("sql", "chart") and sql:
            df, final_sql, old_err = execute_with_retry(question, sql)
            np_stats = numpy_stats_summary(df)
            answer_text = summarize_result(question, final_sql, df, np_stats, chart_type)
            st.session_state.sql = final_sql
            st.session_state.df = df
            st.session_state.chart_type = chart_type
            st.session_state.x_col = x_col
            st.session_state.y_col = y_col
            st.session_state.chart_title = chart_title

        else:
            answer_text = reply or "Hello! I am your CA voice assistant. You can ask me about sales, profit, loss, or request a chart."
            st.session_state.sql = ""
            st.session_state.df = None
            st.session_state.chart_type = "none"

        active_chat["messages"].append({"role": "user", "content": question})
        active_chat["messages"].append({"role": "assistant", "content": answer_text})

        if active_chat["title"] == "New CA Chat" and question:
            active_chat["title"] = question[:30] + ("..." if len(question) > 30 else "")

        audio_b64 = text_to_speech_b64(answer_text)

        st.session_state.answer_text = answer_text
        st.session_state.answer_audio_b64 = audio_b64
        st.session_state.answer_id += 1

        st.rerun()

    except Exception as e:
        st.session_state.error = str(e)
        st.rerun()
