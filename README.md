# VideoMind-AI

Terminal and Streamlit meeting assistant with Whisper, Sarvam AI, Groq,
LangChain, ChromaDB, and yt-dlp.

## Streamlit deployment

1. Select `app.py` as the Streamlit entry point.
2. Streamlit will use Python 3.14 if the existing app environment is already
   configured for it. `audioop-lts` supplies the removed `audioop` module.
3. Add these values under Streamlit Community Cloud **Secrets**:

```toml
GROQ_API_KEY = "..."
SARVAM_API_KEY = "..."
SARVAM_STT_MODEL = "saaras:v4"
WHISPER_MODEL = "small"
```

Do not commit `.env` or `.streamlit/secrets.toml`. The repository ignores both
files.

Run locally with:

```bash
pip install -r requirements.txt
streamlit run app.py
```
