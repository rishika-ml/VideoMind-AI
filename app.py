
import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Load Streamlit Cloud secrets into the environment before project modules
# initialize their API-backed clients.
try:
    for secret_name in (
        "GROQ_API_KEY",
        "SARVAM_API_KEY",
        "SARVAM_STT_MODEL",
        "WHISPER_MODEL",
    ):
        secret_value = st.secrets.get(secret_name)

        if secret_value:
            os.environ[secret_name] = str(secret_value)
except FileNotFoundError:
    pass

# ==========================================
# PROJECT IMPORTS
# ==========================================

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarize import summarize_transcript

from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions
)

from core.rag_engine import build_rag_chain


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MeetMind AI | Meeting Assistant",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# SESSION STATE
# ==========================================

defaults = {
    "processed": False,
    "transcript": "",
    "summary": "",
    "action_items": "",
    "decisions": "",
    "questions": "",
    "rag_chain": None,
    "chat_history": [],
    "source_name": ""
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(
            circle at 10% 5%,
            rgba(76, 29, 149, 0.25),
            transparent 30%
        ),
        radial-gradient(
            circle at 90% 15%,
            rgba(30, 64, 175, 0.20),
            transparent 30%
        ),
        #090d19;

    color: #f1f5f9;
}

.block-container {
    max-width: 1200px;
    padding-top: 1rem;
    padding-bottom: 3rem;
}

/* HERO SECTION */

.hero {
    text-align: center;
    padding: 55px 20px 45px;
    margin-bottom: 15px;
}

.hero-tag {
    display: inline-block;
    padding: 9px 20px;
    border-radius: 30px;

    background: rgba(139, 92, 246, 0.12);
    border: 1px solid rgba(167, 139, 250, 0.3);

    color: #c4b5fd;
    font-size: 12px;
    letter-spacing: 1.5px;
    font-weight: 600;
}

.hero h1 {
    font-size: 58px;
    font-weight: 800;
    margin: 22px 0 12px;

    background: linear-gradient(
        90deg,
        #ffffff,
        #c4b5fd,
        #60a5fa
    );

    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    color: #a1a1b5;
    font-size: 16px;
    line-height: 1.8;
}

/* SECTION HEADINGS */

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #f1f5f9;
    margin: 12px 0 18px;
}

/* DASHBOARD CARDS */

.info-card {
    background: linear-gradient(
        135deg,
        rgba(124, 58, 237, 0.15),
        rgba(37, 99, 235, 0.10)
    );

    border: 1px solid rgba(167, 139, 250, 0.2);
    border-radius: 16px;
    padding: 20px;
    min-height: 115px;
}

.info-card h3 {
    color: #c4b5fd;
    font-size: 14px;
    margin-bottom: 12px;
}

.info-card p {
    color: #f8fafc;
    font-size: 22px;
    font-weight: 700;
    margin: 0;
}

/* BUTTONS */

.stButton > button {
    width: 100%;
    border: none;
    border-radius: 12px;
    padding: 13px 20px;

    font-weight: 700;
    color: white;

    background: linear-gradient(
        90deg,
        #7c3aed,
        #2563eb
    );

    transition: 0.3s ease;
}

.stButton > button:hover {
    border: none;
    transform: translateY(-2px);

    box-shadow:
        0 8px 25px rgba(124, 58, 237, 0.3);
}

/* INPUT FIELDS */

.stTextInput input,
.stTextArea textarea {
    background: #111827 !important;
    color: white !important;
    border: 1px solid #374151 !important;
    border-radius: 10px !important;
}

/* SELECT BOX */

div[data-baseweb="select"] > div {
    background: #111827;
    border-color: #374151;
    border-radius: 10px;
}

/* TABS */

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background: transparent;
}

.stTabs [data-baseweb="tab"] {
    color: #a5b4fc;
    border-radius: 10px;
}

.stTabs [aria-selected="true"] {
    color: white !important;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #64748b;
    font-size: 12px;
    padding: 35px 0 5px;
}

hr {
    border-color: rgba(148, 163, 184, 0.15);
}

/* MOBILE RESPONSIVENESS */

@media (max-width: 768px) {

    .hero {
        padding: 35px 10px;
    }

    .hero h1 {
        font-size: 40px;
    }

    .hero p {
        font-size: 14px;
    }

}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HERO SECTION
# Using Streamlit HTML renderer
# ==========================================

st.html("""
<div class="hero">

    <div class="hero-tag">
        ✦ POWERED BY ARTIFICIAL INTELLIGENCE
    </div>

    <h1>MeetMind AI</h1>

    <p>
        Transform your meetings into intelligent insights.
        <br>
        Transcribe, summarize, extract and chat with your meetings.
    </p>

</div>
""")


# ==========================================
# AUDIO INPUT SECTION
# ==========================================

st.markdown(
    '<div class="section-title">🎙️ Start a New Meeting</div>',
    unsafe_allow_html=True
)

with st.container(border=True):

    source_type = st.radio(
        "Choose your audio source",
        ["YouTube URL", "Upload Audio File"],
        horizontal=True
    )

    youtube_url = None
    uploaded_file = None

    if source_type == "YouTube URL":

        youtube_url = st.text_input(
            "YouTube meeting link",
            placeholder="https://www.youtube.com/watch?v=..."
        )

    else:

        uploaded_file = st.file_uploader(
            "Upload your meeting recording",
            type=[
                "wav",
                "mp3",
                "m4a",
                "mp4",
                "mpeg",
                "webm",
                "ogg"
            ],
            help="Upload your meeting audio or video."
        )

    language = st.selectbox(
        "Meeting language",
        ["English", "Hinglish"]
    )

    st.markdown("")

    process_button = st.button(
        "✨ Generate Meeting Intelligence",
        use_container_width=True
    )


# ==========================================
# PROCESS MEETING
# ==========================================

if process_button:

    if source_type == "YouTube URL" and not youtube_url:

        st.warning("Please enter a YouTube URL.")

    elif source_type == "Upload Audio File" and uploaded_file is None:

        st.warning("Please upload an audio file.")

    else:

        temp_path = None
        chunks = []

        # Avoid showing an old report if a new run fails
        st.session_state.processed = False

        try:

            progress = st.progress(0)
            status = st.empty()

            # STEP 1: PREPARE AUDIO

            status.info("📥 Preparing your meeting audio...")

            if source_type == "YouTube URL":

                source = youtube_url.strip()
                source_name = "YouTube Meeting"

            else:

                suffix = Path(uploaded_file.name).suffix or ".wav"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                source = temp_path
                source_name = uploaded_file.name

            # Download / convert / chunk

            chunks = process_input(source)

            if not chunks:
                raise ValueError("No audio chunks were created.")

            progress.progress(20)

            # STEP 2: TRANSCRIPTION

            status.info("🎧 Transcribing your meeting...")

            transcript = transcribe_all(
                chunks,
                language=language.lower()
            )

            if not transcript or not transcript.strip():
                raise ValueError(
                    "Transcription returned empty text."
                )

            progress.progress(45)

            # STEP 3: SUMMARY

            status.info("🧠 Generating meeting summary...")

            summary = summarize_transcript(transcript)

            progress.progress(60)

            # STEP 4: EXTRACT INFORMATION

            status.info(
                "📌 Extracting action items and decisions..."
            )

            action_items = extract_action_items(transcript)

            decisions = extract_key_decisions(transcript)

            questions = extract_questions(transcript)

            progress.progress(78)

            # STEP 5: BUILD RAG

            status.info(
                "🔎 Building your meeting knowledge base..."
            )

            rag_chain = build_rag_chain(transcript)

            progress.progress(100)

            # SAVE RESULTS

            st.session_state.transcript = transcript
            st.session_state.summary = summary
            st.session_state.action_items = action_items
            st.session_state.decisions = decisions
            st.session_state.questions = questions
            st.session_state.rag_chain = rag_chain
            st.session_state.source_name = source_name
            st.session_state.processed = True
            st.session_state.chat_history = []

            status.success(
                "Your meeting intelligence is ready!"
            )

            st.success(
                "🎉 Meeting successfully processed!"
            )

        except Exception as e:

            st.error(
                f"Something went wrong: {str(e)}"
            )

        finally:

            # CLEAN UP TEMPORARY CHUNKS

            for chunk in chunks:

                try:
                    if os.path.exists(chunk):
                        os.remove(chunk)

                except OSError:
                    pass

            # CLEAN UP UPLOADED TEMPORARY FILE

            if temp_path and os.path.exists(temp_path):

                try:
                    os.remove(temp_path)

                except OSError:
                    pass


# ==========================================
# MEETING DASHBOARD
# ==========================================

if st.session_state.processed:

    st.markdown("---")

    st.markdown(
        '<div class="section-title">'
        '📊 Meeting Intelligence Dashboard'
        '</div>',
        unsafe_allow_html=True
    )

    st.caption(
        f"Processed recording: {st.session_state.source_name}"
    )

    # DASHBOARD CARDS

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("""
        <div class="info-card">
            <h3>📝 TRANSCRIPT</h3>
            <p>Ready</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:

        st.markdown("""
        <div class="info-card">
            <h3>🧠 AI SUMMARY</h3>
            <p>Generated</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:

        st.markdown("""
        <div class="info-card">
            <h3>🔎 MEETING RAG</h3>
            <p>Active</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # REPORT TABS

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "✨ Summary",
        "📌 Action Items",
        "🎯 Decisions",
        "❓ Questions",
        "📄 Transcript"
    ])

    with tab1:

        st.markdown("### Meeting Summary")
        st.write(st.session_state.summary)

    with tab2:

        st.markdown("### Action Items")
        st.write(st.session_state.action_items)

    with tab3:

        st.markdown("### Key Decisions")
        st.write(st.session_state.decisions)

    with tab4:

        st.markdown("### Open Questions")
        st.write(st.session_state.questions)

    with tab5:

        st.markdown("### Full Meeting Transcript")

        st.text_area(
            "Transcript",
            value=st.session_state.transcript,
            height=400,
            disabled=True
        )

        st.download_button(
            "⬇️ Download Transcript",
            data=st.session_state.transcript,
            file_name="meeting_transcript.txt",
            mime="text/plain"
        )


    # ======================================
    # CHAT WITH MEETING
    # ======================================

    st.markdown("---")

    st.markdown(
        '<div class="section-title">'
        '💬 Chat With Your Meeting'
        '</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Ask anything about the meeting. "
        "Your AI assistant uses the meeting transcript "
        "as its knowledge base."
    )

    # DISPLAY CHAT HISTORY

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # CHAT INPUT

    user_question = st.chat_input(
        "Ask something about your meeting..."
    )

    if user_question:

        st.session_state.chat_history.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Thinking about your meeting..."
            ):

                try:

                    answer = st.session_state.rag_chain.invoke(
                        user_question
                    )

                    if isinstance(answer, dict):

                        answer = answer.get(
                            "answer",
                            answer.get("output", str(answer))
                        )

                    answer = str(answer)

                    st.markdown(answer)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:

                    st.error(
                        f"Unable to generate answer: {e}"
                    )


# ==========================================
# FOOTER
# ==========================================

st.html("""
<div class="footer">

    MEETMIND AI · INTELLIGENT MEETING ASSISTANT

    <br><br>

    Built with Python · Streamlit · Whisper · Sarvam AI
    · LangChain · ChromaDB

    <br><br>

    Designed & Developed by Rishika

</div>
""")
