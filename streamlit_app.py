import streamlit as st
import streamlit.components.v1 as components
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

# ---------- Custom Listening UI Component ----------
mic_component = components.declare_component(
    "mic_component",
    path="mic_component"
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

# Render Google-style Listening component
result = mic_component(
    answer_audio_b64=st.session_state.answer_audio_b64,
    answer_id=st.session_state.answer_id,
    answer_text=st.session_state.answer_text,
    key="mic_ui",
    default=None
)

# When new voice is recorded and auto-stopped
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

# Display results as text (no voice note player)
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
