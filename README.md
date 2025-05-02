# Speech-to-Speech AI Agent API

Python FastAPI backend for a Speech-to-Speech AI Agent using ElevenLabs for STT/TTS and Azure AI Foundry for LLM.

## Setup

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # on Windows: .\.venv\\Scripts\\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy environment variables:
   ```bash
   cp .env.example .env  # on Windows: copy .env.example .env
   ```
4. Fill in the following in `.env`:
   - ELEVENLABS_API_KEY
   - ELEVENLABS_VOICE_ID
   - ELEVENLABS_TTS_MODEL_ID
   - AZURE_OPENAI_ENDPOINT
   - AZURE_OPENAI_KEY
   - AZURE_OPENAI_DEPLOYMENT_NAME
   - AZURE_SYSTEM_PROMPT (optional; defaults to "You are a helpful assistant.")

## Running the Server

Start the FastAPI application:
```bash
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000` and OpenAPI docs at `http://127.0.0.1:8000/docs`.

## Debugging in VS Code

A launch configuration is provided. Open the Run view (Ctrl+Shift+D) and select **Python: FastAPI**, then press F5.

## API Endpoints

- **POST** `/conversations` — initiate a new conversation
- **POST** `/conversations/{conversation_id}/audio` — send user audio for STT, LLM processing, and TTS
- **GET** `/conversations/{conversation_id}` — retrieve conversation status
- **GET** `/conversations/{conversation_id}/transcript` — retrieve full transcript
