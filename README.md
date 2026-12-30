# 🎥 VideoMind AI – Intelligent Video & Meeting Assistant

An AI-powered video and meeting assistant that transforms YouTube videos and audio recordings into meaningful insights. It automatically generates transcripts, concise summaries, action items, key decisions, and answers questions through an interactive AI-powered chat system.

🚀 **Live Demo:** [Try VideoMind AI](https://rishika-ml-videomind-ai-app-xorqvb.streamlit.app/)

## ✨ Features

- **YouTube Video Processing:** Process videos directly using YouTube URLs.
- **Audio File Upload:** Upload local audio recordings for analysis.
- **Multilingual Transcription:** Supports English transcription using OpenAI Whisper and Hinglish transcription using Sarvam AI.
- **AI-Powered Summarization:** Convert lengthy conversations into concise, structured summaries.
- **Action Item Extraction:** Automatically identify tasks and follow-up activities.
- **Key Decision Extraction:** Extract important decisions discussed during meetings.
- **Open Questions Detection:** Identify unresolved questions and discussion points.
- **Interactive AI Chat:** Ask questions about the video or meeting using Retrieval-Augmented Generation (RAG).
- **Downloadable Transcript:** Export the generated transcript for future reference.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Speech-to-Text | OpenAI Whisper, Sarvam AI |
| Generative AI | Groq API |
| LLM Framework | LangChain |
| RAG | Retrieval-Augmented Generation |
| Vector Database | ChromaDB |
| Audio Processing | Pydub, FFmpeg |
| YouTube Processing | yt-dlp |
| Environment Management | python-dotenv |

## ⚙️ How It Works

1. Provide a YouTube URL or upload a local audio file.
2. Select the preferred meeting language.
3. The application processes the audio and divides it into manageable chunks.
4. Speech-to-text models generate the transcript.
5. The LLM analyzes the transcript to generate a summary.
6. Important action items, key decisions, and open questions are extracted.
7. The transcript is stored in a ChromaDB vector database.
8. Ask questions and interact with the meeting content through the RAG-powered chat interface.

## 🧠 Project Architecture

**Input → Audio Processing → Transcription → LLM Analysis → RAG Pipeline → Interactive Chat**

- **Audio Processing:** Downloads YouTube audio or converts uploaded media into WAV format.
- **Transcription:** Uses Whisper for English and Sarvam AI for Hinglish transcription and translation.
- **Analysis:** Uses Groq-powered language models through LangChain.
- **Knowledge Retrieval:** Uses embeddings and ChromaDB to retrieve relevant transcript information.
- **Question Answering:** Generates context-aware responses based on the processed content.

## 📂 Project Structure

```text
VideoMind-AI/
│
├── app.py
├── main.py
├── requirements.txt
├── .env
│
├── core/
│   ├── transcriber.py
│   ├── summarize.py
│   ├── extractor.py
│   ├── rag_engine.py
│   └── vectorstore.py
│
└── utils/
    └── audio_processor.py
```

## 🚀 Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/rishika-ml/VideoMind-AI.git
cd VideoMind-AI
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

**3. Activate the environment**

Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Configure environment variables**

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_groq_api_key
SARVAM_API_KEY=your_sarvam_api_key
```

Add any additional API keys required by your configuration.

**6. Run the application**

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## 🔑 API Requirements

The application may require API credentials for:

- **Groq:** LLM-powered summarization, extraction, and conversational responses.
- **Sarvam AI:** Hinglish speech transcription and translation.

OpenAI Whisper is used for English transcription.

## 🎯 Use Cases

- Meeting transcription and documentation.
- YouTube lecture summarization.
- Online course and tutorial analysis.
- Extracting tasks from discussions.
- Research and content understanding.
- Asking questions about lengthy recordings.

## 🔮 Future Improvements

- Support for more regional languages.
- Speaker identification and diarization.
- Timestamp-based transcript navigation.
- Export summaries and meeting reports as PDF.
- Improved transcription reliability for lengthy recordings.
- Meeting analytics and visual insights.

## 👩‍💻 Developer

**Rishika Mandal**

B.Tech – Computer Science & Engineering | AI & Machine Learning

- GitHub: [rishika-ml](https://github.com/rishika-ml)
- LinkedIn: [Connect with me](https://www.linkedin.com/in/rishika-mandal-4b5ba536/)

---

⭐ If you find this project interesting, consider giving the repository a star!
