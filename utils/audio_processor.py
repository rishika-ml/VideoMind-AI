
import os
import warnings

from imageio_ffmpeg import get_ffmpeg_exe

# FFmpeg configuration
FFMPEG_PATH = get_ffmpeg_exe()

os.environ["PATH"] = (
    os.path.dirname(FFMPEG_PATH)
    + os.pathsep
    + os.environ.get("PATH", "")
)

import yt_dlp

with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    from pydub import AudioSegment

AudioSegment.converter = FFMPEG_PATH

# Project directories
PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DOWNLOAD_DIR = os.path.join(PROJECT_DIR, "downloads")

os.makedirs(DOWNLOAD_DIR, exist_ok=True)


# Download YouTube audio
def download_youtube_audio(url: str) -> str:

    output_path = os.path.join(
        DOWNLOAD_DIR,
        "%(id)s.%(ext)s"
    )

    ydl_opts = {
        "format": (
            "bestaudio[protocol=https]/"
            "bestaudio[protocol=http]/"
            "bestaudio/best"
        ),
        "outtmpl": output_path,
        "ffmpeg_location": FFMPEG_PATH,

        "js_runtimes": {
            "node": {
                "path": r"C:\Program Files\nodejs\node.exe"
            }
        },

        "remote_components": ["ejs:npm"],

        "noplaylist": True,
        "quiet": False,
        "retries": 5,
        "fragment_retries": 5,
        "http_headers": {
            "Referer": "https://www.youtube.com/",
            "Origin": "https://www.youtube.com",
        },

        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],
    }

    cookies_browser = os.getenv("YTDLP_COOKIES_BROWSER", "").strip()
    cookies_file = os.getenv("YTDLP_COOKIES_FILE", "").strip()

    if cookies_file:
        if not os.path.isfile(cookies_file):
            raise FileNotFoundError(
                "YTDLP_COOKIES_FILE points to a file that does not exist."
            )

        ydl_opts["cookiefile"] = cookies_file

    elif cookies_browser:
        ydl_opts["cookiesfrombrowser"] = (cookies_browser,)

    print("Downloading YouTube audio...")

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:

            info = ydl.extract_info(
                url,
                download=True
            )

            filename = ydl.prepare_filename(info)

            base, _ = os.path.splitext(filename)

            wav_path = base + ".wav"

    except yt_dlp.utils.DownloadError as exc:
        message = str(exc)

        if "403" in message or "Sign in to confirm" in message:
            raise RuntimeError(
                "YouTube blocked this download. "
                "Set YTDLP_COOKIES_BROWSER to an authorized browser "
                "(for example, chrome), or set YTDLP_COOKIES_FILE to "
                "a valid Netscape-format cookie export."
            ) from exc

        raise

    if not os.path.exists(wav_path):
        raise FileNotFoundError(
            f"Downloaded WAV file not found: {wav_path}"
        )

    print("Audio downloaded successfully!")

    return wav_path


# Convert local audio/video to WAV
def convert_to_wave(input_path: str) -> str:

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    output_path = (
        os.path.splitext(input_path)[0]
        + "_converted.wav"
    )

    audio = AudioSegment.from_file(input_path)

    audio.export(
        output_path,
        format="wav"
    )

    return output_path


# Split audio into chunks
def chunk_audio(
    wave_path: str,
    chunk_minutes: int = 10
) -> list:

    audio = AudioSegment.from_wav(wave_path)

    chunk_length_ms = chunk_minutes * 60 * 1000

    chunks = []

    for i, start in enumerate(
        range(0, len(audio), chunk_length_ms)
    ):

        chunk = audio[
            start:start + chunk_length_ms
        ]

        chunk_path = (
            f"{wave_path}_chunk_{i}.wav"
        )

        chunk.export(
            chunk_path,
            format="wav"
        )

        chunks.append(chunk_path)

    return chunks


# Process local file or YouTube URL
def process_input(source: str) -> list:

    if source.startswith(
        ("http://", "https://")
    ):

        print(
            "Detected YouTube URL. Downloading audio..."
        )

        wav_path = download_youtube_audio(source)

    else:

        print(
            "Detected local file. Converting to WAV..."
        )

        wav_path = convert_to_wave(source)

    print("Chunking audio...")

    chunks = chunk_audio(wav_path)

    print(
        f"Audio ready - {len(chunks)} chunk(s) created."
    )

    return chunks


# Standalone testing
if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="Download YouTube audio as WAV."
    )

    parser.add_argument(
        "url",
        help="YouTube video URL"
    )

    args = parser.parse_args()

    downloaded_path = download_youtube_audio(
        args.url
    )

    print("Downloaded file:", downloaded_path)
