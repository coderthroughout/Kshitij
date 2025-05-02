import os
import logging
import requests
from dotenv import load_dotenv
load_dotenv()
from stt import transcribe_audio

# Configure logging to show only messages and ensure configuration is applied
logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)

# Quick test with known speech sample
speech_url = "https://storage.googleapis.com/eleven-public-cdn/audio/marketing/nicole.mp3"
logging.info("Transcribing ElevenLabs sample speech from URL...")
try:
    resp = requests.get(speech_url)
    resp.raise_for_status()
    sample_text = transcribe_audio(resp.content, language_code="en")
    logging.info(f"Sample MP3 transcription: {sample_text}")
    print(f"Sample MP3 transcription: {sample_text}", flush=True)
except Exception as e:
    logging.error(f"Error transcribing sample MP3: {e}")


def main():
    sample_dir = os.path.join(os.path.dirname(__file__), 'sample')
    if not os.path.isdir(sample_dir):
        logging.error(f"Sample directory not found: {sample_dir}")
        return

    for filename in os.listdir(sample_dir):
        if not filename.lower().endswith('.wav'):
            continue
        file_path = os.path.join(sample_dir, filename)
        try:
            with open(file_path, 'rb') as f:
                audio_data = f.read()
            logging.info(f"Transcribing {filename}...")
            # force English language detection for reliable transcripts
            text = transcribe_audio(audio_data, language_code="en")
            logging.info(f"{filename} transcription: {text}")
            print(f"{filename} transcription: {text}", flush=True)
        except Exception as e:
            logging.error(f"Error transcribing {filename}: {e}")


if __name__ == '__main__':
    main()
