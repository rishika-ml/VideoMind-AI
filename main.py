
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import project functions
from utils.audio_processor import download_youtube_audio

from core.transcriber import transcribe_all

from core.summarize import summarize_transcript

from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions
)

from core.rag_engine import build_rag_chain


# -----------------------------------------
# STEP 1: GET AUDIO
# -----------------------------------------

def get_audio(youtube_url=None, audio_path=None):

    if youtube_url:
        print("\nDownloading YouTube audio...")
        audio_path = download_youtube_audio(youtube_url)

    if not audio_path:
        raise ValueError("Please provide an audio path or YouTube URL.")

    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    return audio_path


# -----------------------------------------
# STEP 2: TRANSCRIBE AUDIO
# -----------------------------------------

def transcribe_meeting(audio_path, language="english"):

    print("\nTranscribing meeting audio...")

    transcript = transcribe_all(
        [audio_path],
        language=language
    )

    if not transcript or not transcript.strip():
        raise ValueError("Transcription failed or returned empty text.")

    print("\nTranscription completed!")

    return transcript


# -----------------------------------------
# STEP 3: GENERATE MEETING SUMMARY
# -----------------------------------------

def generate_summary(transcript):

    print("\nGenerating meeting summary...")

    summary = summarize_transcript(transcript)

    return summary


# -----------------------------------------
# STEP 4: EXTRACT MEETING INFORMATION
# -----------------------------------------

def extract_meeting_details(transcript):

    print("\nExtracting action items...")

    action_items = extract_action_items(transcript)

    print("\nExtracting key decisions...")

    decisions = extract_key_decisions(transcript)

    print("\nExtracting open questions...")

    questions = extract_questions(transcript)

    return action_items, decisions, questions


# -----------------------------------------
# STEP 5: BUILD RAG PIPELINE
# -----------------------------------------

def create_meeting_rag(transcript):

    print("\nBuilding meeting knowledge base...")

    rag_chain = build_rag_chain(transcript)

    print("RAG pipeline ready!")

    return rag_chain


# -----------------------------------------
# STEP 6: DISPLAY MEETING REPORT
# -----------------------------------------

def display_results(
    transcript,
    summary,
    action_items,
    decisions,
    questions
):

    print("\n" + "=" * 60)
    print("             AI MEETING ASSISTANT REPORT")
    print("=" * 60)

    print("\nMEETING SUMMARY")
    print("-" * 60)
    print(summary)

    print("\nACTION ITEMS")
    print("-" * 60)
    print(action_items)

    print("\nKEY DECISIONS")
    print("-" * 60)
    print(decisions)

    print("\nOPEN QUESTIONS")
    print("-" * 60)
    print(questions)

    print("\nFULL TRANSCRIPT")
    print("-" * 60)
    print(transcript)

    print("\n" + "=" * 60)


# -----------------------------------------
# STEP 7: CHAT WITH MEETING
# -----------------------------------------

def chat_with_meeting(rag_chain):

    print("\n" + "=" * 60)
    print("          CHAT WITH YOUR MEETING")
    print("=" * 60)

    print("Ask questions about your meeting.")
    print("Type 'exit' to stop chatting.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit", "bye"]:
            print("\nChat ended.")
            break

        if not question:
            continue

        try:

            answer = rag_chain.invoke(question)

            print("\nAssistant:", answer)

        except Exception as e:

            print("\nError generating answer:", e)


# -----------------------------------------
# MAIN EXECUTION
# -----------------------------------------

def main():

    print("\nWELCOME TO AI MEETING ASSISTANT")

    # Choose audio source
    print("\nChoose audio source:")
    print("1. Local audio file")
    print("2. YouTube URL")

    choice = input("\nEnter your choice (1/2): ").strip()

    youtube_url = None
    audio_path = None

    if choice == "1":

        audio_path = input(
            "\nEnter audio file path: "
        ).strip().strip('"')

    elif choice == "2":

        youtube_url = input(
            "\nEnter YouTube URL: "
        ).strip()

    else:

        print("Invalid choice.")
        return

    # Choose language
    print("\nChoose meeting language:")
    print("1. English")
    print("2. Hinglish")

    language_choice = input("\nEnter your choice (1/2): ").strip()

    if language_choice == "1":
        language = "english"

    elif language_choice == "2":
        language = "hinglish"

    else:
        print("Invalid language choice.")
        return

    try:

        # Get audio
        audio_path = get_audio(
            youtube_url=youtube_url,
            audio_path=audio_path
        )

        # Transcription
        transcript = transcribe_meeting(
            audio_path,
            language
        )

        # Summary
        summary = generate_summary(transcript)

        # Extract information
        action_items, decisions, questions = extract_meeting_details(
            transcript
        )

        # Build RAG chain
        rag_chain = create_meeting_rag(transcript)

        # Display complete report
        display_results(
            transcript,
            summary,
            action_items,
            decisions,
            questions
        )

        # Start interactive RAG chat
        chat_with_meeting(rag_chain)

    except Exception as e:

        print("\nSomething went wrong:", e)


# -----------------------------------------
# ENTRY POINT
# -----------------------------------------

if __name__ == "__main__":
    main()
