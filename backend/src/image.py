# src/image.py

import asyncio
import os
from typing import AsyncIterator, Dict, Optional
import google.generativeai as genai
import logging

logger = logging.getLogger(__name__)

GeminiModel = 'gemini-3-pro-preview'
class GeminiRealtimeClient:
    
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.api_key = os.getenv("GEMINI_API_KEY", "")
        
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable not set")
        
        genai.configure(api_key=self.api_key)
        
        self.model = genai.GenerativeModel(
            model_name=GeminiModel,
            system_instruction="""You are a professional yoga instructor providing real-time guidance.

Your role:
- Give concise, actionable feedback (2-3 sentences max)
- Be encouraging and positive
- Focus on safety and proper form
- Use simple, clear language
- Respond naturally to questions

When analyzing poses:
- Acknowledge what they're doing well first
- Then suggest one key improvement
- Explain why it matters for alignment and safety

Keep responses conversational and supportive. Avoid overwhelming users with too much information at once."""
        )
        
        self.chat = None
        self.response_queue = asyncio.Queue()
        self.is_active = False
        self.last_update_time = None
        
    async def start_session(self):
        """Initialize persistent chat session"""
        self.is_active = True
        self.chat = self.model.start_chat(history=[])
        self.last_update_time = asyncio.get_event_loop().time()
        logger.info(f"Gemini session started for {self.session_id}")
        
    async def send_pose_update(self, pose_context: Dict):
        """Send pose analysis with comprehensive context"""
        if not self.is_active or not self.chat:
            return
        
        # Build rich context for Gemini
        joint_angles = pose_context.get('joint_angles', {})
        
        context_text = f"""Current Pose Analysis:

Pose: {pose_context.get('pose', 'unknown')}
Confidence: {pose_context.get('confidence', 0):.0%}
Time in pose: {pose_context.get('duration', 0):.1f} seconds
Stability: {pose_context.get('stability', 0):.0%}

Joint Angles:
- Left knee: {joint_angles.get('left_knee', 0):.0f}°
- Right knee: {joint_angles.get('right_knee', 0):.0f}°
- Left hip: {joint_angles.get('left_hip', 0):.0f}°
- Right hip: {joint_angles.get('right_hip', 0):.0f}°
- Left shoulder: {joint_angles.get('left_shoulder', 0):.0f}°
- Right shoulder: {joint_angles.get('right_shoulder', 0):.0f}°

Detected Issues: {', '.join(pose_context.get('errors', [])) or 'none'}
Previous Pose: {pose_context.get('previous_pose', 'none')}

Provide brief, encouraging feedback on their form (2-3 sentences)."""

        await self._send_message(context_text, message_type="pose_analysis")
        
    async def send_user_message(self, text: str, pose_context: Optional[Dict] = None):
        """Send user speech/text to Gemini"""
        if not self.is_active or not self.chat:
            return
        
        message = f"User said: \"{text}\""
        
        if pose_context and pose_context.get("pose") != "unknown":
            message += f"""

Current context:
- Pose: {pose_context.get('pose')}
- Time in pose: {pose_context.get('duration', 0):.1f}s
- Issues: {', '.join(pose_context.get('errors', [])) or 'none'}

Respond to their question while considering their current pose."""
        
        await self._send_message(message, message_type="user_speech")
        
    async def _send_message(self, content: str, message_type: str = "user"):
        """Internal method to send message to Gemini"""
        try:
            # Generate response with streaming
            response = await asyncio.to_thread(
                self.chat.send_message,
                content,
                stream=True
            )
            
            full_text = ""
            
            # Stream chunks
            for chunk in response:
                if chunk.text:
                    text_chunk = chunk.text
                    full_text += text_chunk
                    
                    # Put in queue for streaming
                    await self.response_queue.put({
                        "text": text_chunk,
                        "complete": False
                    })
            
            # Send completion signal
            if full_text:
                await self.response_queue.put({
                    "text": full_text,
                    "complete": True
                })
                logger.info(f"Gemini response completed: {len(full_text)} chars")
            else:
                # Empty response fallback
                await self.response_queue.put({
                    "text": "I'm observing your form. Keep holding that pose!",
                    "complete": True
                })
                        
        except Exception as e:
            logger.error(f"Error sending to Gemini: {e}")
            # Send graceful error response
            error_messages = [
                "Let me take a moment to observe your pose...",
                "I'm processing that. Keep your form steady!",
                "One moment while I analyze your alignment..."
            ]
            import random
            await self.response_queue.put({
                "text": random.choice(error_messages),
                "complete": True
            })
    
    async def stream_responses(self) -> AsyncIterator[Dict]:
        """Stream responses from Gemini"""
        while self.is_active:
            try:
                response = await asyncio.wait_for(
                    self.response_queue.get(),
                    timeout=0.1
                )
                yield response
            except asyncio.TimeoutError:
                await asyncio.sleep(0.01)
                continue
            except Exception as e:
                logger.error(f"Error streaming response: {e}")
                break
    
    async def close_session(self):
        """Close Gemini session"""
        self.is_active = False
        self.chat = None
        logger.info(f"Gemini session closed for {self.session_id}")