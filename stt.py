import os
import logging
from dotenv import load_dotenv
from io import BytesIO
from elevenlabs.client import ElevenLabs

# Load environment and configure logging
load_dotenv()
logging.basicConfig(level=logging.INFO)

# Initialize ElevenLabs client
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
client = ElevenLabs(api_key=ELEVENLABS_API_KEY)

MODEL_ID = "scribe_v1"


def transcribe_audio(audio_data: bytes, language_code: str = None, diarize: bool = False) -> str:
    """
    Transcribe audio bytes to text using ElevenLabs SDK.
    """
    # prepare audio
    audio_buffer = BytesIO(audio_data)
    # build parameters for SDK call
    params = {
        "file": audio_buffer,
        "model_id": MODEL_ID,
        "tag_audio_events": False,
        "diarize": diarize
    }
    if language_code:
        params["language_code"] = language_code
    response = client.speech_to_text.convert(**params)
    text = response.text
    # if text is empty, log full response model for debugging
    if not text:
        try:
            full = response.model_dump()
        except Exception:
            full = str(response)
        logging.info(f"Full STT response model: {full}")
    logging.info(f"Transcription result: {text}")
    return text
