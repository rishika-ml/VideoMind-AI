
import whisper
import os
import time
from pathlib import Path

from pydub import AudioSegment
from sarvamai import SarvamAI
from dotenv import load_dotenv
import httpx

from sarvamai.core.api_error import ApiError

# Load environment variables
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# Configuration
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")

SARVAM_MODEL = os.getenv(
    "SARVAM_STT_MODEL",
    "saaras:v4"
).strip().strip('"').strip("'")

SARVAM_SUPPORTED_MODELS = {"saaras:v3", "saaras:v4"}

if SARVAM_MODEL not in SARVAM_SUPPORTED_MODELS:
    raise RuntimeError(
        f"Unsupported SARVAM_STT_MODEL '{SARVAM_MODEL}'. "
        "Use 'saaras:v3' or 'saaras:v4'."
    )

SARVAM_PIECE_SECONDS = 25
SARVAM_REQUEST_TIMEOUT_SECONDS = 120
SARVAM_MAX_ATTEMPTS = 3
SARVAM_RETRY_DELAY_SECONDS = 2

_model = None

# Initialize Sarvam client
sarvam_client = (
    SarvamAI(
        api_subscription_key=SARVAM_API_KEY,
        timeout=SARVAM_REQUEST_TIMEOUT_SECONDS
    )
    if SARVAM_API_KEY
    else None
)


# Load Whisper model
def load_model():
    global _model

    if _model is None:
        print("Loading Whisper model...")
        _model = whisper.load_model(WHISPER_MODEL)
        print("Whisper model loaded successfully!")

    return _model


# Whisper transcription
def whisper_transcribe(chunk_path: str) -> str:

    model = load_model()

    result = model.transcribe(
        chunk_path,
        task="transcribe"
    )

    return result["text"].strip()


# Send one audio piece to Sarvam
def send_to_sarvam(piece_path: str) -> str:

    if sarvam_client is None:
        raise RuntimeError("SARVAM_API_KEY is not set!")

    last_error = None

    for attempt in range(1, SARVAM_MAX_ATTEMPTS + 1):

        try:
            with open(piece_path, "rb") as audio_file:

                response = sarvam_client.speech_to_text.transcribe(
                    file=audio_file,
                    model=SARVAM_MODEL,
                    mode="translate",
                    request_options={
                        "timeout_in_seconds":
                            SARVAM_REQUEST_TIMEOUT_SECONDS,
                        "max_retries": 0
                    }
                )

            return (response.transcript or "").strip()

        except (
            httpx.TimeoutException,
            httpx.WriteTimeout,
            httpx.RemoteProtocolError
        ) as exc:
            last_error = exc

            if attempt == SARVAM_MAX_ATTEMPTS:
                break

            print(
                f"Sarvam temporary network failure "
                f"(attempt {attempt}/{SARVAM_MAX_ATTEMPTS}); "
                f"retrying in {SARVAM_RETRY_DELAY_SECONDS}s..."
            )

            time.sleep(SARVAM_RETRY_DELAY_SECONDS)

        except ApiError as exc:
            if exc.status_code == 408:
                last_error = exc

                if attempt == SARVAM_MAX_ATTEMPTS:
                    break

                print(
                    f"Sarvam upload timed out on the server "
                    f"(attempt {attempt}/{SARVAM_MAX_ATTEMPTS}); "
                    f"retrying in "
                    f"{SARVAM_RETRY_DELAY_SECONDS}s..."
                )

                time.sleep(SARVAM_RETRY_DELAY_SECONDS)
                continue

            raise RuntimeError(
                f"Sarvam transcription failed "
                f"(HTTP {exc.status_code}, {type(exc).__name__}): "
                f"{exc.body}"
            ) from exc

        except Exception as exc:
            raise RuntimeError(
                f"Sarvam transcription failed "
                f"({type(exc).__name__}): {exc}"
            ) from exc

    raise RuntimeError(
        f"Sarvam transcription failed after "
        f"{SARVAM_MAX_ATTEMPTS} attempts "
        f"(HTTP {getattr(last_error, 'status_code', 'network')}, "
        f"{type(last_error).__name__}): "
        f"{getattr(last_error, 'body', last_error)}"
    )


# Sarvam transcription with audio splitting
def transcribe_chunk_sarvam(chunk_path: str) -> str:

    if not SARVAM_API_KEY:
        raise RuntimeError(
            "SARVAM_API_KEY is not set in environment / .env"
        )

    print(f"Sarvam model: {SARVAM_MODEL}")

    audio = AudioSegment.from_file(chunk_path)

    piece_ms = SARVAM_PIECE_SECONDS * 1000

    full_text = []

    total_pieces = (
        len(audio) + piece_ms - 1
    ) // piece_ms

    for i, start in enumerate(
        range(0, len(audio), piece_ms)
    ):

        piece = audio[start:start + piece_ms]

        piece_path = f"{chunk_path}_sv_{i}.wav"

        try:
            piece.export(piece_path, format="wav")

            print(
                f"Sending Sarvam piece {i + 1}/{total_pieces}..."
            )

            try:
                text = send_to_sarvam(piece_path)

            except Exception as exc:
                raise RuntimeError(
                    f"Sarvam piece {i + 1}/{total_pieces} failed: {exc}"
                ) from exc

            if text:
                full_text.append(text)
            else:
                print(
                    f"Sarvam piece {i + 1}/{total_pieces} "
                    "contained no speech; continuing."
                )

        finally:
            if os.path.exists(piece_path):
                os.remove(piece_path)

    if not full_text:
        raise RuntimeError(
            "Sarvam returned no speech for any audio piece."
        )

    return " ".join(full_text).strip()


# Select transcription engine
def transcribe_chunk(
    chunk_path: str,
    language: str = "english"
) -> str:

    language = language.lower().strip()

    if language == "hinglish":

        print("Using Sarvam AI for transcription...")

        return transcribe_chunk_sarvam(chunk_path)

    print("Using Whisper for transcription...")

    return whisper_transcribe(chunk_path)


# Transcribe all chunks
def transcribe_all(
    chunks: list,
    language: str = "english"
) -> str:

    full_transcript = []

    engine = (
        "Sarvam AI"
        if language.lower().strip() == "hinglish"
        else "Whisper"
    )

    print(f"Using {engine} for transcription.")

    for i, chunk in enumerate(chunks):

        print(
            f"Transcribing chunk {i + 1}/{len(chunks)}..."
        )

        text = transcribe_chunk(
            chunk,
            language=language
        )

        full_transcript.append(text)

    print("Transcription complete!")

    return " ".join(full_transcript).strip()
