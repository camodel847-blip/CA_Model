import streamlit as st
import os
import json
import sqlite3
import urllib.request
import urllib.parse
import pandas as pd
import urllib3
from urllib3.filepost import encode_multipart_formdata
from gtts import gTTS
import io

# ---------- Load API keys from Streamlit Secrets ----------
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
DB_PATH = "ca_model.db"

# ---------- 1. Speech -> Text (Groq API) ----------
def speech_to_text(audio_bytes):
    body, content_type = encode_multipart_formdata({
        "file": ("audio.wav", audio_bytes, "audio/wav"),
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

# ---------- 2. Text -> SQL (Gemini API) ----------
def text_to_sql(user_question):
    model_name = "gemini-1.5-flash"   # or "gemini-flash-latest"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent?key={GEMINI_API_KEY}"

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
        raise Exception(f"Gemini error {e.code}: {e.read().decode('utf-8')}")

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

# ---------- 4. Text -> Speech (Google TTS via gTTS) ----------
def text_to_speech(text):
    tts = gTTS(text=text, lang="en")
    audio_buffer = io.BytesIO()
    tts.write_to_fp(audio_buffer)
    audio_buffer.seek(0)
    return audio_buffer

# ==========================================
# STREAMLIT UI
# ==========================================
st.set_page_config(page_title="CA Voice Assistant", layout="centered")
st.title("🎙️ CA Voice Assistant")
st.markdown("Record your question below. The model will answer with voice.")

audio_value = st.audio_input("Record your question", key="mic_input")

if audio_value is not None:
    st.write("Processing your voice...")
    audio_bytes = audio_value.read()

    try:
        question = speech_to_text(audio_bytes)
        st.success(f"**You asked:** {question}")

        sql = text_to_sql(question)
        st.code(sql, language="sql")

        df = run_sql(sql)
        st.dataframe(df)

        if df.empty:
            answer_text = "No records found for your question."
        else:
            answer_text = "The result is: " + df.head(3).to_string(index=False)

        audio_buffer = text_to_speech(answer_text)
        st.audio(audio_buffer, format="audio/mp3")

    except Exception as e:
        st.error(f"An error occurred: {e}")
