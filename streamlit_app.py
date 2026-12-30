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
import time
import datetime
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import urllib3
from urllib3.filepost import encode_multipart_formdata
from gtts import gTTS

# ==========================================================
# PAGE CONFIG
# ==========================================================
st.set_page_config(page_title="CA Voice Assistant", layout="wide")

# ==========================================================
# LOAD API KEYS
# ==========================================================
GROQ_API_KEY = st.secrets["GROQ_API_KEY"].strip()
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"].strip()
DB_PATH = "ca_model.db"

# ==========================================================
# 1. BOTTOM INPUT BAR + MIC COMPONENT (v21)
# ==========================================================
MIC_NAME = "mic_gemini_v21"
MIC_DIR = os.path.join(tempfile.gettempdir(), MIC_NAME)
os.makedirs(MIC_DIR, exist_ok=True)

with open(os.path.join(MIC_DIR, "index.html"), "w", encoding="utf-8") as f:
    f.write(r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8" />
<style>
  html, body {
    margin: 0;
    padding: 0;
    background: transparent;
    font-family: 'Segoe UI', Roboto, -apple-system, sans-serif;
    user-select: none;
    overflow: hidden;
  }
  .dock-wrap {
    display: flex;
    justify-content: flex-start;
    align-items: center;
    padding: 4px 0;
    height: 76px;
    box-sizing: border-box;
  }
  .dock {
    display: flex;
    align-items: center;
    width: 100%;
    background: #ffffff;
    border: 1px solid #d8dbe2;
    border-radius: 999px;
    padding: 6px 10px 6px 20px;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08);
    gap: 8px;
    box-sizing: border-box;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
  }
  .dock:focus-within {
    border-color: #9bb8ff;
    box-shadow: 0 4px 20px rgba(66, 133, 244, 0.18);
  }
  .dock.recording {
    border-color: #ef4444;
    box-shadow: 0 0 0 3px rgba(239, 68, 68, 0.14), 0 4px 16px rgba(239, 68, 68, 0.2);
  }
  .dock.processing {
    border-color: #f59e0b;
  }
  .icon-btn {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    border: none;
    background: transparent;
    color: #4b5563;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    padding: 0;
    flex-shrink: 0;
    transition: background 0.15s, color 0.15s, transform 0.12s;
  }
  .icon-btn:hover {
    background: #f1f3f4;
    color: #111827;
  }
  #textInput {
    flex: 1;
    min-width: 0;
    background: transparent;
    border: none;
    outline: none;
    color: #1f2937;
    font-size: 15px;
    padding: 8px 4px;
  }
  #textInput::placeholder {
    color: #8e96a3;
  }
  .mode-pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    color: #374151;
    font-size: 14px;
    font-weight: 500;
    padding: 6px 10px;
    border-radius: 999px;
    cursor: default;
    flex-shrink: 0;
    white-space: nowrap;
  }
  #micBtn {
    color: #374151;
  }
  #micBtn.recording {
    background: #fee2e2;
    color: #dc2626;
    animation: recPulse 1.2s infinite;
  }
  #micBtn.processing {
    color: #d97706;
    background: #fef3c7;
    cursor: default;
  }
  #sendBtn {
    background: #2563eb;
    color: #ffffff;
    opacity: 0;
    pointer-events: none;
    transform: scale(0.85);
    transition: opacity 0.15s, transform 0.15s, background 0.15s;
  }
  #sendBtn.visible {
    opacity: 1;
    pointer-events: auto;
    transform: scale(1);
  }
  #sendBtn:hover {
    background: #1d4ed8;
  }
  @keyframes recPulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(239,68,68,0.35); }
    50% { box-shadow: 0 0 0 6px rgba(239,68,68,0.08); }
  }
</style>
</head>
<body>
  <div class="dock-wrap">
    <div class="dock" id="dock">
      <input id="textInput" type="text" placeholder="Ask CA Assist" autocomplete="off" />

      <span class="mode-pill">Auto
        <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <polyline points="6 9 12 15 18 9"></polyline>
        </svg>
      </span>

      <button id="sendBtn" class="icon-btn" title="Send" type="button">
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <line x1="12" y1="19" x2="12" y2="5"></line>
          <polyline points="5 12 12 5 19 12"></polyline>
        </svg>
      </button>

      <button id="micBtn" class="icon-btn" title="Tap to speak" type="button">
        <svg id="micIcon" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
          <rect x="9" y="3" width="6" height="11" rx="3"></rect>
          <path d="M5 11a7 7 0 0 0 14 0"></path>
          <line x1="12" y1="18" x2="12" y2="21"></line>
        </svg>
      </button>
    </div>
  </div>

<script>
  let mode = "idle";
  let mediaRecorder = null;
  let audioChunks = [];
  let audioContext = null;
  let analyser = null;
  let dataArray = null;
  let stream = null;
  let hasSpoken = false;
  let lastVoiceTime = 0;
  let animFrameId = null;
  let lastStateToken = null;

  const dock = document.getElementById("dock");
  const textInput = document.getElementById("textInput");
  const sendBtn = document.getElementById("sendBtn");
  const micBtn = document.getElementById("micBtn");
  const micIcon = document.getElementById("micIcon");

  function sendMessage(type, data = {}) {
    window.parent.postMessage(
      Object.assign({ isStreamlitMessage: true, type: type }, data),
      "*"
    );
  }

  sendMessage("streamlit:componentReady", { apiVersion: 1 });
  sendMessage("streamlit:setFrameHeight", { height: 80 });

  const MIC_SVG = `<rect x="9" y="3" width="6" height="11" rx="3"></rect>
    <path d="M5 11a7 7 0 0 0 14 0"></path>
    <line x1="12" y1="18" x2="12" y2="21"></line>`;
  const STOP_SVG = `<rect x="7" y="7" width="10" height="10" rx="2" fill="currentColor" stroke="none"></rect>`;

  function setUI() {
    dock.classList.remove("recording", "processing");
    micBtn.classList.remove("recording", "processing");

    if (mode === "idle") {
      textInput.disabled = false;
      textInput.placeholder = "Ask CA Assist";
      micBtn.disabled = false;
      micBtn.title = "Tap to speak";
      micIcon.innerHTML = MIC_SVG;
      updateSendVisibility();
    } else if (mode === "recording") {
      textInput.disabled = true;
      textInput.placeholder = "Listening...";
      micBtn.disabled = false;
      micBtn.title = "Click to stop recording";
      dock.classList.add("recording");
      micBtn.classList.add("recording");
      micIcon.innerHTML = STOP_SVG;
      sendBtn.classList.remove("visible");
    } else if (mode === "processing") {
      textInput.disabled = true;
      textInput.placeholder = "Thinking...";
      micBtn.disabled = true;
      micBtn.title = "Processing...";
      dock.classList.add("processing");
      micBtn.classList.add("processing");
      micIcon.innerHTML = MIC_SVG;
      sendBtn.classList.remove("visible");
    }
  }

  function updateSendVisibility() {
    if (mode === "idle" && textInput.value.trim().length > 0) {
      sendBtn.classList.add("visible");
    } else {
      sendBtn.classList.remove("visible");
    }
  }

  textInput.addEventListener("input", updateSendVisibility);

  textInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      sendText();
    }
  });

  sendBtn.addEventListener("click", sendText);

  function sendText() {
    const val = textInput.value.trim();
    if (!val || mode !== "idle") return;
    mode = "processing";
    setUI();
    textInput.value = "";
    sendMessage("streamlit:setComponentValue", {
      value: {
        id: Date.now(),
        text: val,
        mime: "text"
      },
      dataType: "json"
    });
  }

  micBtn.addEventListener("click", () => {
    if (mode === "recording") {
      stopRecording();
    } else if (mode === "idle") {
      startRecording();
    }
  });

  async function startRecording() {
    if (mode !== "idle") return;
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
          setUI();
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
      setUI();
      monitorVolume();
    } catch (err) {
      mode = "idle";
      setUI();
      textInput.placeholder = "Mic permission needed";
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

  window.addEventListener("message", (event) => {
    if (!event.data || event.data.type !== "streamlit:render") return;
    const args = event.data.args || {};
    const token = args.state_token;

    if (lastStateToken === null) {
      lastStateToken = token;
      return;
    }

    if (token !== undefined && token !== lastStateToken) {
      lastStateToken = token;
      mode = "idle";
      setUI();
    }
  });

  setUI();
</script>
</body>
</html>
""")

mic_component = components.declare_component(MIC_NAME, path=MIC_DIR)

# ==========================================================
# 2. HIDDEN AUDIO PLAYER COMPONENT (v21)
# ==========================================================
AUDIO_NAME = "audio_auto_v21"
AUDIO_DIR = os.path.join(tempfile.gettempdir(), AUDIO_NAME)
os.makedirs(AUDIO_DIR, exist_ok=True)

with open(os.path.join(AUDIO_DIR, "index.html"), "w", encoding="utf-8") as f:
    f.write(r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8" />
<style>
  html, body { margin: 0; background: transparent; overflow: hidden; height: 0; }
</style>
</head>
<body>
<script>
  let lastId = 0;
  let currentAudio = null;
  let pendingPlay = null;

  function stopAudio() {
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

  function speakFallback(text) {
    if ("speechSynthesis" in window && text) {
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.rate = 1.0;
      window.speechSynthesis.speak(u);
    }
  }

  function playAudio(b64, text) {
    stopAudio();
    setTimeout(() => {
      currentAudio = new Audio("data:audio/mp3;base64," + b64);
      currentAudio.onerror = () => speakFallback(text);
      const p = currentAudio.play();
      if (p && p.catch) {
        p.catch(() => {
          pendingPlay = { b64, text };
          speakFallback(text);
        });
      }
    }, 180);
  }

  function tryPendingOnGesture() {
    if (pendingPlay) {
      const { b64, text } = pendingPlay;
      pendingPlay = null;
      stopAudio();
      currentAudio = new Audio("data:audio/mp3;base64," + b64);
      currentAudio.play().catch(() => speakFallback(text));
    }
  }

  document.addEventListener("click", tryPendingOnGesture);
  document.addEventListener("keydown", tryPendingOnGesture);
  document.addEventListener("touchstart", tryPendingOnGesture);

  window.addEventListener("message", (event) => {
    if (!event.data || event.data.type !== "streamlit:render") return;
    const args = event.data.args || {};
    const answerId = args.answer_id || 0;
    const b64 = args.answer_audio_b64 || "";
    const text = args.answer_text || "";

    if (answerId > lastId) {
      lastId = answerId;
      if (b64) playAudio(b64, text);
      else if (text) speakFallback(text);
    }
  });

  window.parent.postMessage(
    { isStreamlitMessage: true, type: "streamlit:componentReady", apiVersion: 1 },
    "*"
  );
  window.parent.postMessage(
    { isStreamlitMessage: true, type: "streamlit:setFrameHeight", height: 0 },
    "*"
  );
</script>
</body>
</html>
""")

audio_component = components.declare_component(AUDIO_NAME, path=AUDIO_DIR)

# ==========================================================
# 3. API & DATABASE HELPERS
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


def init_memory_table():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS ca_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT,
            sql_query TEXT,
            answer TEXT,
            rating INTEGER,
            corrected_sql TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()


init_memory_table()


def save_feedback(question, sql_query, answer, rating, corrected_sql=""):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """INSERT INTO ca_memory (question, sql_query, answer, rating, corrected_sql, created_at)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (question, sql_query, answer, rating, corrected_sql, datetime.datetime.now().isoformat())
    )
    conn.commit()
    conn.close()


def get_learned_examples(limit=5):
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("""
            SELECT question, sql_query, corrected_sql
            FROM ca_memory
            WHERE rating = 1 OR (corrected_sql IS NOT NULL AND corrected_sql != '')
            ORDER BY id DESC LIMIT ?
        """, (limit,))
        rows = cur.fetchall()
        conn.close()
        examples = []
        for q, sql_q, corr in rows:
            final_sql = corr if corr and corr.strip() else sql_q
            if q and final_sql:
                examples.append({"question": q, "sql": final_sql})
        return examples
    except Exception:
        return []


def route_and_generate_sql(user_question, history):
    schema = get_db_schema()
    history_text = "\n".join([f"{m['role']}: {m['content']}" for m in history[-5:]])
    learned = get_learned_examples(5)
    learned_text = ""
    if learned:
        learned_text = "Learned examples from past feedback:\n" + "\n".join(
            [f'Q: "{ex["question"]}" -> SQL: {ex["sql"]}' for ex in learned]
        )

    prompt = f"""
You are "CA Assist", a friendly, expert Chartered Accountant AI voice assistant.
You are connected to a SQLite database table named `transactions`.

Exact database columns:
{schema}

{learned_text}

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


def numpy_stats_summary(df):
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


def generate_chart(df, chart_type, x_col, y_col, title):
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


def text_to_speech_b64(text):
    tts = gTTS(text=text, lang="en")
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def typewriter_stream(text, initial_delay=0.45):
    time.sleep(initial_delay)
    words = text.split(" ")
    for i, w in enumerate(words):
        if i == len(words) - 1:
            yield w
        else:
            yield w + " "
        time.sleep(0.065)


def build_greeting():
    return "Hello! I am your Chartered Accountant AI assistant. How can I help you today?"


# ==========================================================
# 4. SESSION STATE & CHAT MANAGEMENT
# ==========================================================
def create_new_chat():
    greeting = build_greeting()
    try:
        greeting_audio = text_to_speech_b64(greeting)
    except Exception:
        greeting_audio = ""

    now = datetime.datetime.now()
    chat_id = str(int(now.timestamp() * 1000))  # numeric key, no dots
    chat = {
        "id": chat_id,
        "title": "New chat",
        "pinned": False,
        "date_key": now.strftime("%Y-%m-%d"),
        "created_at": now.strftime("%Y-%m-%d %H:%M"),
        "messages": [
            {"role": "assistant", "content": greeting, "is_new": True}
        ]
    }
    st.session_state.chats.insert(0, chat)
    st.session_state.active_chat_id = chat_id
    st.session_state.pending_audio_b64 = greeting_audio
    st.session_state.answer_id = st.session_state.get("answer_id", 0) + 1
    st.session_state.question = ""
    st.session_state.sql = ""
    st.session_state.df = None
    st.session_state.chart_type = "none"
    st.session_state.x_col = ""
    st.session_state.y_col = ""
    st.session_state.chart_title = ""
    st.session_state.error = None


for key, default in {
    "chats": [],
    "active_chat_id": None,
    "last_audio_id": None,
    "pending_audio_b64": "",
    "answer_id": 0,
    "question": "",
    "sql": "",
    "df": None,
    "chart_type": "none",
    "x_col": "",
    "y_col": "",
    "chart_title": "",
    "error": None,
    "renaming_chat_id": None,
    "greeting_version": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

GREETING_VERSION = "v12_dots_fixed_280_sidebar"
if st.session_state.get("greeting_version") != GREETING_VERSION:
    st.session_state.chats = []
    st.session_state.active_chat_id = None
    st.session_state.renaming_chat_id = None
    st.session_state.greeting_version = GREETING_VERSION

if not st.session_state.chats:
    create_new_chat()

for c in st.session_state.chats:
    if "pinned" not in c:
        c["pinned"] = False
    if "date_key" not in c:
        c["date_key"] = c.get("created_at", datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))[:10]


def get_active_chat():
    for c in st.session_state.chats:
        if c["id"] == st.session_state.active_chat_id:
            return c
    return st.session_state.chats[0]


active_chat = get_active_chat()
today_str = datetime.datetime.now().strftime("%Y-%m-%d")

# ==========================================================
# GLOBAL LAYOUT + 280px SIDEBAR + UNIFIED PILL + 3-DOT CSS
# ==========================================================
st.markdown(
    """
    <style>
    /* FIXED 280px SIDEBAR */
    section[data-testid="stSidebar"] {
        width: 280px !important;
        min-width: 280px !important;
        max-width: 280px !important;
        background-color: #f9fafb !important;
        border-right: 1px solid #e5e7eb !important;
    }
    div[data-testid="stSidebarResizer"] {
        display: none !important;
    }
    div[data-testid="stSidebarUserContent"] {
        padding: 1rem 0.75rem !important;
    }

    .block-container {
        max-width: 820px !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        margin: 0 auto !important;
    }

    .st-key-dock_container {
        position: sticky;
        bottom: 8px;
        z-index: 9999;
        background: transparent;
        width: 100%;
    }

    /* Top "+ New chat" pill button */
    .st-key-new_chat_box button {
        background-color: #ffffff !important;
        color: #1f2937 !important;
        border: 1px solid #e5e7eb !important;
        border-radius: 999px !important;
        font-weight: 500 !important;
        font-size: 14px !important;
        padding: 7px 14px !important;
        min-height: 38px !important;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04) !important;
        justify-content: center !important;
    }
    .st-key-new_chat_box button:hover {
        background-color: #f3f4f6 !important;
        border-color: #d1d5db !important;
    }

    /* Unified chat pill container */
    [class*="st-key-chatrow_active_"] {
        background-color: #dbeafe !important;
        border-radius: 10px !important;
        padding: 2px 4px 2px 2px !important;
        margin-bottom: 3px !important;
    }
    [class*="st-key-chatrow_inactive_"] {
        background-color: transparent !important;
        border-radius: 10px !important;
        padding: 2px 4px 2px 2px !important;
        margin-bottom: 3px !important;
    }
    [class*="st-key-chatrow_inactive_"]:hover {
        background-color: #eceef2 !important;
    }

    /* Row layout: no gap between title and dots */
    [class*="st-key-chatrow_"] div[data-testid="stHorizontalBlock"] {
        gap: 0px !important;
        align-items: center !important;
        flex-wrap: nowrap !important;
    }

    /* Title column */
    [class*="st-key-chatrow_"] div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:first-child {
        flex: 1 1 auto !important;
        min-width: 0 !important;
        width: auto !important;
    }
    [class*="st-key-chatrow_"] div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:first-child button {
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 5px 6px !important;
        min-height: 32px !important;
        width: 100% !important;
        display: flex !important;
        justify-content: flex-start !important;
        align-items: center !important;
        text-align: left !important;
    }
    [class*="st-key-chatrow_"] div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:first-child button div[data-testid="stMarkdownContainer"] {
        display: flex !important;
        justify-content: flex-start !important;
        align-items: center !important;
        text-align: left !important;
        width: 100% !important;
        overflow: hidden !important;
    }
    [class*="st-key-chatrow_"] div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:first-child button p {
        text-align: left !important;
        margin: 0 !important;
        width: 100% !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        white-space: nowrap !important;
        font-size: 14px !important;
        line-height: 1.3 !important;
    }
    [class*="st-key-chatrow_active_"] div[data-testid="column"]:first-child button p {
        color: #2563eb !important;
        font-weight: 500 !important;
    }
    [class*="st-key-chatrow_inactive_"] div[data-testid="column"]:first-child button p {
        color: #1f2937 !important;
        font-weight: 400 !important;
    }

    /* Menu column: fixed 40px wide so dots fit */
    [class*="st-key-chatrow_"] div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:last-child {
        flex: 0 0 40px !important;
        width: 40px !important;
        min-width: 40px !important;
        max-width: 40px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
    }

    /* Hide ONLY the popover built-in arrow icon */
    [class*="st-key-chatrow_"] div[data-testid="stPopover"] button svg,
    [class*="st-key-chatrow_"] div[data-testid="stPopover"] button [data-testid="stIconMaterial"],
    [class*="st-key-chatrow_"] div[data-testid="stPopover"] button span[data-testid="stIconMaterial"],
    [class*="st-key-chatrow_"] div[data-testid="stPopover"] button .material-symbols-rounded,
    [class*="st-key-chatrow_"] div[data-testid="stPopover"] button i,
    [class*="st-key-chatrow_"] div[data-testid="stPopover"] button::after,
    [class*="st-key-chatrow_"] button[data-testid="stPopoverButton"]::after {
        display: none !important;
        content: none !important;
        width: 0 !important;
        height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    /* Popover button: wide enough for all 3 dots */
    [class*="st-key-chatrow_"] div[data-testid="stPopover"],
    [class*="st-key-chatrow_"] div[data-testid="stPopover"] > div {
        width: 36px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
    }
    [class*="st-key-chatrow_"] div[data-testid="stPopover"] button,
    [class*="st-key-chatrow_"] button[data-testid="stPopoverButton"] {
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 2px 4px !important;
        width: 36px !important;
        min-width: 36px !important;
        height: 28px !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 0 !important;
        overflow: visible !important;
    }
    [class*="st-key-chatrow_"] div[data-testid="stPopover"] button:hover {
        background-color: rgba(0, 0, 0, 0.06) !important;
        border-radius: 6px !important;
    }
    [class*="st-key-chatrow_"] div[data-testid="stPopover"] button div[data-testid="stMarkdownContainer"] {
        width: auto !important;
        min-width: 26px !important;
        display: flex !important;
        justify-content: center !important;
        align-items: center !important;
        overflow: visible !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    [class*="st-key-chatrow_"] div[data-testid="stPopover"] button p {
        font-size: 16px !important;
        font-weight: 700 !important;
        color: #64748b !important;
        letter-spacing: 1.5px !important;
        line-height: 1 !important;
        width: auto !important;
        min-width: 24px !important;
        overflow: visible !important;
        text-overflow: clip !important;
        white-space: nowrap !important;
        text-align: center !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    [class*="st-key-chatrow_active_"] div[data-testid="stPopover"] button p {
        color: #2563eb !important;
    }

    /* Popover dropdown menu: compact, left-aligned, no gaps */
    div[data-baseweb="popover"] div[data-testid="stPopoverBody"],
    div[data-testid="stPopoverBody"] {
        padding: 4px !important;
        min-width: 110px !important;
        border-radius: 10px !important;
        background: #ffffff !important;
    }
    div[data-baseweb="popover"] div[data-testid="stVerticalBlock"],
    div[data-testid="stPopoverBody"] div[data-testid="stVerticalBlock"] {
        gap: 2px !important;
        padding: 0 !important;
        margin: 0 !important;
    }
    div[data-baseweb="popover"] button,
    div[data-testid="stPopoverBody"] button {
        background-color: transparent !important;
        color: #202124 !important;
        border: none !important;
        border-radius: 6px !important;
        justify-content: flex-start !important;
        text-align: left !important;
        font-weight: 400 !important;
        font-size: 13px !important;
        padding: 5px 10px !important;
        min-height: 28px !important;
        height: 28px !important;
        width: 100% !important;
        margin: 0 !important;
        box-shadow: none !important;
    }
    div[data-baseweb="popover"] button:hover,
    div[data-testid="stPopoverBody"] button:hover {
        background-color: #f1f3f4 !important;
    }
    div[data-baseweb="popover"] button div[data-testid="stMarkdownContainer"],
    div[data-testid="stPopoverBody"] button div[data-testid="stMarkdownContainer"] {
        justify-content: flex-start !important;
        text-align: left !important;
        width: 100% !important;
    }
    div[data-baseweb="popover"] button p,
    div[data-testid="stPopoverBody"] button p {
        color: #202124 !important;
        text-align: left !important;
        font-size: 13px !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ==========================================================
# 5. SIDEBAR: NEW CHAT + UNIFIED ROWS + 3-DOT MENU
# ==========================================================
with st.sidebar:
    new_btn_box = st.container(key="new_chat_box")
    with new_btn_box:
        if st.button("+ New chat", use_container_width=True, key="new_chat_sidebar"):
            create_new_chat()
            st.rerun()

    pinned_chats = [c for c in st.session_state.chats if c.get("pinned")]
    unpinned_chats = [c for c in st.session_state.chats if not c.get("pinned")]
    today_chats = [c for c in unpinned_chats if c.get("date_key") == today_str]
    earlier_chats = [c for c in unpinned_chats if c.get("date_key") != today_str]

    def render_chat_row(chat):
        cid = chat["id"]

        if st.session_state.get("renaming_chat_id") == cid:
            new_name = st.text_input(
                "Rename chat",
                value=chat["title"],
                key=f"rename_input_{cid}",
                label_visibility="collapsed"
            )
            c_save, c_cancel = st.columns([1, 1])
            with c_save:
                if st.button("Save", key=f"save_rename_{cid}", use_container_width=True):
                    if new_name.strip():
                        chat["title"] = new_name.strip()
                    st.session_state.renaming_chat_id = None
                    st.rerun()
            with c_cancel:
                if st.button("Cancel", key=f"cancel_rename_{cid}", use_container_width=True):
                    st.session_state.renaming_chat_id = None
                    st.rerun()
            return

        is_active = (cid == st.session_state.active_chat_id)
        row_key = f"chatrow_active_{cid}" if is_active else f"chatrow_inactive_{cid}"

        row_box = st.container(key=row_key)
        with row_box:
            row_main, row_menu = st.columns([6.5, 1], vertical_alignment="center")

            with row_main:
                prefix = "[Pinned] " if chat.get("pinned") else ""
                if st.button(f"{prefix}{chat['title']}", key=f"select_chat_{cid}", use_container_width=True):
                    st.session_state.active_chat_id = cid
                    st.session_state.answer_id += 1
                    st.rerun()

            with row_menu:
                with st.popover("•••"):
                    if st.button("Rename", key=f"menu_rename_{cid}", use_container_width=True):
                        st.session_state.renaming_chat_id = cid
                        st.rerun()

                    pin_label = "Unpin" if chat.get("pinned") else "Pin"
                    if st.button(pin_label, key=f"menu_pin_{cid}", use_container_width=True):
                        chat["pinned"] = not chat.get("pinned", False)
                        st.rerun()

                    if st.button("Delete", key=f"menu_delete_{cid}", use_container_width=True):
                        st.session_state.chats = [
                            c for c in st.session_state.chats if c["id"] != cid
                        ]
                        if not st.session_state.chats:
                            create_new_chat()
                        elif st.session_state.active_chat_id == cid:
                            st.session_state.active_chat_id = st.session_state.chats[0]["id"]
                        st.session_state.answer_id += 1
                        st.rerun()

    if pinned_chats:
        st.markdown("<div style='font-size:12px;color:#6b7280;font-weight:600;margin:10px 0 4px 0;'>Pinned</div>", unsafe_allow_html=True)
        for chat in pinned_chats:
            render_chat_row(chat)

    if today_chats:
        st.markdown("<div style='font-size:12px;color:#6b7280;font-weight:600;margin:10px 0 4px 0;'>Today</div>", unsafe_allow_html=True)
        for chat in today_chats:
            render_chat_row(chat)

    if earlier_chats:
        st.markdown("<div style='font-size:12px;color:#6b7280;font-weight:600;margin:10px 0 4px 0;'>Earlier</div>", unsafe_allow_html=True)
        for chat in earlier_chats:
            render_chat_row(chat)

# ==========================================================
# 6. VISIBLE HEADER
# ==========================================================
st.markdown(
    """
    <div style="display:flex;align-items:center;gap:10px;padding-top:4px;margin-bottom:8px;">
        <span style="font-size:24px;font-family:Georgia,serif;font-weight:600;color:#111827;">
            Evening thoughts — CA Assist
        </span>
    </div>
    """,
    unsafe_allow_html=True
)

# ==========================================================
# 7. HIDDEN AUDIO COMPONENT
# ==========================================================
latest_answer_text = ""
if active_chat["messages"]:
    latest_answer_text = active_chat["messages"][-1]["content"]

audio_component(
    answer_audio_b64=st.session_state.pending_audio_b64,
    answer_id=st.session_state.answer_id,
    answer_text=latest_answer_text,
    key=AUDIO_NAME,
    default=None
)

# ==========================================================
# 8. CONVERSATION AREA
# ==========================================================
if st.session_state.error:
    st.error(f"An error occurred: {st.session_state.error}")

total_msgs = len(active_chat["messages"])
for idx, msg in enumerate(active_chat["messages"]):
    is_last = (idx == total_msgs - 1)
    if msg["role"] == "user":
        st.chat_message("user").write(msg["content"])
    else:
        with st.chat_message("assistant"):
            if is_last and msg.get("is_new"):
                st.write_stream(typewriter_stream(msg["content"], initial_delay=0.45))
                msg["is_new"] = False
            else:
                st.write(msg["content"])

if st.session_state.sql:
    with st.expander("View Generated SQL"):
        st.code(st.session_state.sql, language="sql")

if st.session_state.df is not None:
    st.markdown("### Query Result")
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
            st.markdown(f"### {st.session_state.chart_title or 'Chart'}")
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.warning("Could not generate the requested chart from this result.")

# ==========================================================
# 9. FEEDBACK / MEMORY SECTION
# ==========================================================
if st.session_state.question:
    st.markdown("### Teach CA Assist (Feedback Memory)")
    fb_col1, fb_col2 = st.columns(2)

    with fb_col1:
        good = st.button("Correct answer", key="fb_good")
    with fb_col2:
        bad = st.button("Needs improvement", key="fb_bad")

    if good:
        save_feedback(
            st.session_state.question,
            st.session_state.sql,
            latest_answer_text,
            1,
            ""
        )
        st.success("Saved to memory! Future similar questions will use this example.")

    if bad:
        corrected = st.text_input("Optional: paste corrected SQL or note", key="fb_corrected")
        if st.button("Save correction", key="fb_save_corr"):
            save_feedback(
                st.session_state.question,
                st.session_state.sql,
                latest_answer_text,
                0,
                corrected
            )
            st.success("Correction saved! CA Assist will learn from it in future prompts.")

st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

# ==========================================================
# 10. BOTTOM DOCK
# ==========================================================
dock_container = st.container(key="dock_container")
with dock_container:
    result = mic_component(
        key=MIC_NAME,
        state_token=st.session_state.answer_id,
        default=None
    )

# ==========================================================
# 11. PROCESS INCOMING VOICE OR TEXT INPUT
# ==========================================================
if result and result.get("id") != st.session_state.last_audio_id:
    st.session_state.last_audio_id = result["id"]
    st.session_state.error = None

    try:
        if result.get("mime") == "text" and result.get("text"):
            question = result["text"].strip()
        elif result.get("audio_base64"):
            audio_bytes = base64.b64decode(result["audio_base64"])
            mime = result.get("mime", "audio/webm")
            question = speech_to_text(audio_bytes, mime)
        else:
            raise ValueError("Could not hear or read any input. Please try again.")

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
            answer_text = reply or "Hello! I am your Chartered Accountant AI assistant. How can I help you today?"
            st.session_state.sql = ""
            st.session_state.df = None
            st.session_state.chart_type = "none"

        active_chat["messages"].append({"role": "user", "content": question})
        active_chat["messages"].append({"role": "assistant", "content": answer_text, "is_new": True})

        if active_chat["title"] in ("New chat", "New CA Chat") and question:
            active_chat["title"] = question[:34] + ("..." if len(question) > 34 else "")

        audio_b64 = text_to_speech_b64(answer_text)
        st.session_state.pending_audio_b64 = audio_b64
        st.session_state.answer_id += 1

        st.rerun()

    except Exception as e:
        st.session_state.error = str(e)
        st.session_state.answer_id += 1
        st.rerun()
