# src/schemas.py

from pydantic import BaseModel
from typing import Optional, List, Dict

class VideoFrameMessage(BaseModel):
    type: str = "video_frame"
    image: str

class SpeechTextMessage(BaseModel):
    type: str = "speech_text"
    text: str

class PoseFeedbackMessage(BaseModel):
    type: str = "pose_feedback"
    data: Dict

class GeminiMessage(BaseModel):
    type: str = "gemini_message"
    text: str
    complete: bool = False

def parse_message(data: dict):
    """Parse incoming message"""
    msg_type = data.get("type")
    
    if msg_type == "video_frame":
        return VideoFrameMessage(**data)
    elif msg_type == "speech_text":
        return SpeechTextMessage(**data)
    
    return None
