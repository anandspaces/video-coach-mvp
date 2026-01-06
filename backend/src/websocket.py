# src/websocket.py

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from typing import Dict
import json
import asyncio
import logging

from src.pose_detector import PoseDetector
from src.gemini_client import GeminiRealtimeClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter()
sessions: Dict[str, dict] = {}

@router.websocket("/ws/coach/{session_id}")
async def websocket_coach(websocket: WebSocket, session_id: str):
    await websocket.accept()
    
    # Initialize session
    pose_detector = PoseDetector()
    gemini_client = GeminiRealtimeClient(session_id)
    
    current_time = asyncio.get_event_loop().time()
    
    sessions[session_id] = {
        "websocket": websocket,
        "pose_detector": pose_detector,
        "gemini_client": gemini_client,
        "pose_history": [],
        "chat_history": [],
        "current_pose": None,
        "previous_pose": None,
        "pose_start_time": current_time,
        "last_gemini_update": 0,
        "pending_user_speech": False,
        "gemini_healthy": True
    }
    
    logger.info(f"Session {session_id} connected")
    
    try:
        # Start Gemini session
        await gemini_client.start_session()
        
        # Send welcome message
        await websocket.send_json({
            "type": "system",
            "text": "Connected! I'm your AI yoga coach. Show me your pose and I'll guide you."
        })
        
        # Handle incoming messages and stream responses
        receive_task = asyncio.create_task(handle_messages(websocket, session_id))
        gemini_task = asyncio.create_task(stream_gemini_responses(websocket, session_id))
        
        await asyncio.gather(receive_task, gemini_task)
        
    except WebSocketDisconnect:
        logger.info(f"Session {session_id} disconnected")
    except Exception as e:
        logger.error(f"Error in session {session_id}: {e}")
    finally:
        # Cleanup
        if session_id in sessions:
            await sessions[session_id]["gemini_client"].close_session()
            del sessions[session_id]
        logger.info(f"Session {session_id} cleaned up")


async def handle_messages(websocket: WebSocket, session_id: str):
    """Handle incoming WebSocket messages"""
    session = sessions.get(session_id)
    if not session:
        return
    
    while True:
        try:
            data = await websocket.receive_text()
            message = json.loads(data)
            msg_type = message.get("type")
            
            if msg_type == "video_frame":
                await process_video_frame(session, message)
                
            elif msg_type == "speech_text":
                await process_speech(session, message)
                
            elif msg_type == "ping":
                await websocket.send_json({"type": "pong"})
                
        except WebSocketDisconnect:
            break
        except Exception as e:
            logger.error(f"Error handling message: {e}")


async def process_video_frame(session: dict, message: dict):
    """Process video frame and extract pose data"""
    try:
        image_data = message.get("image")
        if not image_data:
            return
        
        pose_detector = session["pose_detector"]
        gemini_client = session["gemini_client"]
        
        # Detect pose
        pose_result = pose_detector.process_frame(image_data)
        
        if pose_result:
            # Store in history
            session["pose_history"].append(pose_result)
            if len(session["pose_history"]) > 30:  # Keep last 30 frames (~2-3 seconds)
                session["pose_history"].pop(0)
            
            # Update current pose tracking
            current_pose = pose_result.get("pose")
            if current_pose != session["current_pose"]:
                session["previous_pose"] = session["current_pose"]
                session["current_pose"] = current_pose
                session["pose_start_time"] = asyncio.get_event_loop().time()
            
            # Send pose feedback to UI
            await session["websocket"].send_json({
                "type": "pose_feedback",
                "data": pose_result
            })
            
            # Check if we should send to Gemini
            if should_send_to_gemini(session):
                context = build_pose_context(session)
                await gemini_client.send_pose_update(context)
                session["last_gemini_update"] = asyncio.get_event_loop().time()
                session["pending_user_speech"] = False
                
    except Exception as e:
        logger.error(f"Error processing frame: {e}")


async def process_speech(session: dict, message: dict):
    """Process speech input from user"""
    try:
        text = message.get("text", "")
        if not text:
            return
        
        # Mark that user spoke - prioritize response
        session["pending_user_speech"] = True
        
        # Add to chat history
        session["chat_history"].append({
            "role": "user",
            "content": text,
            "type": "speech"
        })
        
        # Send to UI
        await session["websocket"].send_json({
            "type": "user_message",
            "text": text
        })
        
        # Send to Gemini with pose context
        context = build_pose_context(session)
        await session["gemini_client"].send_user_message(text, context)
        
    except Exception as e:
        logger.error(f"Error processing speech: {e}")


async def stream_gemini_responses(websocket: WebSocket, session_id: str):
    """Stream responses from Gemini to client"""
    session = sessions.get(session_id)
    if not session:
        return
    
    gemini_client = session["gemini_client"]
    
    try:
        async for response in gemini_client.stream_responses():
            # Send each token/chunk to client
            await websocket.send_json({
                "type": "gemini_message",
                "text": response.get("text", ""),
                "complete": response.get("complete", False)
            })
            
            # Add to chat history if complete
            if response.get("complete"):
                session["chat_history"].append({
                    "role": "assistant",
                    "content": response.get("text", "")
                })
                
    except Exception as e:
        logger.error(f"Error streaming Gemini responses: {e}")


def should_send_to_gemini(session: dict) -> bool:
    """Determine if we should send pose update to Gemini"""
    current_time = asyncio.get_event_loop().time()
    
    # PRIORITY 1: User just spoke
    if session.get("pending_user_speech"):
        return True
    
    # PRIORITY 2: Time-based - send every 2 seconds minimum
    last_update = session.get("last_gemini_update", 0)
    if current_time - last_update > 2.0:
        return True
    
    # PRIORITY 3: Significant changes
    pose_history = session["pose_history"]
    if len(pose_history) < 10:
        return False
    
    latest = pose_history[-1]
    previous = pose_history[-10]
    
    # Pose changed
    if latest.get("pose") != previous.get("pose"):
        return True
    
    # New error appeared
    latest_errors = set(latest.get("errors", []))
    previous_errors = set(previous.get("errors", []))
    if latest_errors - previous_errors:
        return True
    
    # Confidence improved significantly (they're getting it!)
    if latest.get("confidence", 0) - previous.get("confidence", 0) > 0.2:
        return True
    
    # Error fixed
    if previous_errors - latest_errors:
        return True
    
    return False


def build_pose_context(session: dict) -> dict:
    """Build comprehensive pose context for Gemini"""
    pose_history = session["pose_history"]
    if not pose_history:
        return {}
    
    latest_pose = pose_history[-1]
    current_time = asyncio.get_event_loop().time()
    
    # Calculate duration in current pose
    pose_start = session.get("pose_start_time", current_time)
    duration = current_time - pose_start
    
    return {
        "pose": latest_pose.get("pose", "unknown"),
        "errors": latest_pose.get("errors", []),
        "confidence": latest_pose.get("confidence", 0),
        "joint_angles": latest_pose.get("joint_angles", {}),
        "stability": calculate_stability(pose_history),
        "duration": duration,
        "previous_pose": session.get("previous_pose")
    }


def calculate_stability(pose_history: list) -> float:
    """Calculate pose stability from recent history"""
    if len(pose_history) < 5:
        return 0.5
    
    recent = pose_history[-5:]
    confidences = [p.get("confidence", 0) for p in recent]
    
    # Stability is inverse of variance
    avg = sum(confidences) / len(confidences)
    variance = sum((c - avg) ** 2 for c in confidences) / len(confidences)
    
    stability = max(0, 1 - variance * 2)
    return round(stability, 2)