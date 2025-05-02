import os
import requests
import logging
from io import BytesIO

ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "poEW3PCG8KXTNM5mO0hE")
ELEVENLABS_TTS_MODEL_ID = os.getenv("ELEVENLABS_TTS_MODEL_ID", "eleven_turbo_v2")

# Configure logging
logger = logging.getLogger(__name__)

def synthesize_speech(text: str) -> bytes:
    """
    Send text to ElevenLabs TTS API and return audio content as bytes.
    Uses the more reliable HTTP API instead of WebSockets.
    """
    if not ELEVENLABS_API_KEY:
        logger.error("Missing ELEVENLABS_API_KEY in environment")
        raise ValueError("ElevenLabs API key not found in environment variables")
        
    if not ELEVENLABS_VOICE_ID or ELEVENLABS_VOICE_ID == "your_elevenlabs_voice_id":
        logger.error("Missing valid ELEVENLABS_VOICE_ID in environment")
        raise ValueError("Invalid ElevenLabs voice ID. Please set a valid ELEVENLABS_VOICE_ID in .env")
    
    logger.info(f"Synthesizing speech with voice ID {ELEVENLABS_VOICE_ID} and model ID {ELEVENLABS_TTS_MODEL_ID}")
    
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}"
    
    headers = {
        "Accept": "audio/wav",
        "Content-Type": "application/json",
        "xi-api-key": ELEVENLABS_API_KEY
    }
    
    payload = {
        "text": text,
        "model_id": ELEVENLABS_TTS_MODEL_ID,
        "voice_settings": {
            "stability": 0.5,
            "similarity_boost": 0.8,
            "style": 0.0,
            "use_speaker_boost": True
        }
    }
    
    try:
        response = requests.post(url, json=payload, headers=headers)
        response.raise_for_status()
        
        audio_content = response.content
        logger.info(f"Successfully synthesized {len(audio_content)} bytes of audio")
        return audio_content
        
    except requests.exceptions.RequestException as e:
        logger.error(f"Error synthesizing speech: {str(e)}")
        if hasattr(e.response, 'text'):
            logger.error(f"ElevenLabs API response: {e.response.text}")
        
        # Fallback to a simple error tone if TTS fails
        import wave
        import struct
        
        # Generate a simple error tone as fallback
        buf = BytesIO()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            for i in range(8000):
                value = int(32767 * 0.3 * (i % 32 / 32))
                data = struct.pack('<h', value)
                wf.writeframes(data)
        logger.warning("Using fallback error tone audio")
        return buf.getvalue()
