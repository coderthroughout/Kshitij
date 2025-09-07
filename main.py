import logging
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException, UploadFile, File, Body
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from uuid import uuid4
import datetime
import os
from stt import transcribe_audio
from tts import synthesize_speech
from llm import generate_response

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Speech-to-Speech AI Agent API")
# CORS configuration to allow calls from frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_URL", "http://localhost:3001")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class InitiateConversationRequest(BaseModel):
    agent_id: Optional[str]

class InitiateConversationResponse(BaseModel):
    conversation_id: str
    status: str
    start_time: str

class AudioResponse(BaseModel):
    status: str
    message: str
    audio_url: str

class ConversationStatusResponse(BaseModel):
    conversation_id: str
    status: str
    start_time: str
    end_time: Optional[str]
    error_message: Optional[str]

class TranscriptItem(BaseModel):
    speaker: str
    text: str
    timestamp: str

# In-memory storage
conversations = {}
transcripts = {}

@app.post("/conversations", response_model=InitiateConversationResponse, status_code=201)
async def initiate_conversation():
    logger.info("Initializing conversation")
    conversation_id = str(uuid4())
    start_time = datetime.datetime.utcnow().isoformat()
    conversations[conversation_id] = {"status": "started", "start_time": start_time}
    transcripts[conversation_id] = []
    logger.info(f"Conversation created with ID: {conversation_id}")
    return InitiateConversationResponse(
        conversation_id=conversation_id,
        status="started",
        start_time=start_time
    )

@app.post("/conversations/{conversation_id}/audio", response_model=AudioResponse)
async def send_audio(conversation_id: str, audio: UploadFile = File(...)):
    logger.info(f"Received audio for conversation {conversation_id}, filename: {audio.filename}, content_type: {audio.content_type}")
    if conversation_id not in conversations:
        logger.error(f"Conversation ID not found: {conversation_id}")
        raise HTTPException(status_code=404, detail="Conversation ID not found")
    contents = await audio.read()
    # transcribe audio to text (language auto-detected)
    transcription = transcribe_audio(contents)
    user_timestamp = datetime.datetime.utcnow().isoformat()
    transcripts[conversation_id].append(TranscriptItem(speaker="user", text=transcription, timestamp=user_timestamp))
    agent_response = generate_response(transcription, [item.dict() for item in transcripts[conversation_id]])
    agent_timestamp = datetime.datetime.utcnow().isoformat()
    transcripts[conversation_id].append(TranscriptItem(speaker="agent", text=agent_response, timestamp=agent_timestamp))
    
    # Generate unique filename for this response using timestamp
    timestamp = int(datetime.datetime.utcnow().timestamp())
    audio_bytes = synthesize_speech(agent_response)
    audio_dir = os.path.join("audio_responses", conversation_id)
    os.makedirs(audio_dir, exist_ok=True)
    filename = f"response_{timestamp}.wav"
    file_path = os.path.join(audio_dir, filename)
    with open(file_path, "wb") as f:
        f.write(audio_bytes)
    audio_url = f"/conversations/{conversation_id}/audio/{filename}"
    
    # update conversation status
    conversations[conversation_id]["status"] = "completed"
    conversations[conversation_id]["end_time"] = datetime.datetime.utcnow().isoformat()
    return AudioResponse(status="completed", message=agent_response, audio_url=audio_url)

@app.get("/conversations/{conversation_id}/audio/{filename}")
async def get_audio_response(conversation_id: str, filename: str):
    file_path = os.path.join("audio_responses", conversation_id, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Audio response not found")
    return FileResponse(file_path, media_type="audio/wav")

@app.get("/conversations/{conversation_id}", response_model=ConversationStatusResponse)
async def get_conversation_status(conversation_id: str):
    if conversation_id not in conversations:
        raise HTTPException(status_code=404, detail="Conversation ID not found")
    conv = conversations[conversation_id]
    return ConversationStatusResponse(
        conversation_id=conversation_id,
        status=conv.get("status"),
        start_time=conv.get("start_time"),
        end_time=conv.get("end_time"),
        error_message=conv.get("error_message")
    )

@app.get("/conversations/{conversation_id}/transcript", response_model=List[TranscriptItem])
async def get_transcript(conversation_id: str):
    if conversation_id not in transcripts:
        raise HTTPException(status_code=404, detail="Conversation ID not found")
    return transcripts[conversation_id]
