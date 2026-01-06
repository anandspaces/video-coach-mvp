# src/gemini_client.py

import asyncio
import json
from typing import AsyncIterator, Dict, Optional
import aiohttp
import os

class GeminiRealtimeClient:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.api_key = os.getenv("GEMINI_API_KEY", "")
        self.conversation_history = []
        self.response_queue = asyncio.Queue()
        self.is_active = False
        
        # Gemini API endpoint (using Messages API for streaming)
        self.api_url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-pro:streamGenerateContent"
        
    async def start_session(self):
        """Initialize Gemini session"""
        self.is_active = True
        
        # Set system prompt
        system_prompt = """You are a professional yoga instructor providing real-time guidance.

Your role:
- Give concise, actionable feedback (2-3 sentences max)
- Be encouraging and positive
- Focus on safety and proper form
- Use simple, clear language
- Respond naturally to questions

When analyzing poses:
- Acknowledge what they're doing well first
- Then suggest one key improvement
- Explain why it matters

Keep responses conversational and supportive."""

        self.conversation_history.append({
            "role": "system",
            "content": system_prompt
        })
        
    async def send_pose_update(self, pose_context: Dict):
        """Send pose analysis to Gemini"""
        if not self.is_active:
            return
        
        context_text = f"""
Pose: {pose_context.get('pose', 'unknown')}
Confidence: {pose_context.get('confidence', 0):.0%}
Errors detected: {', '.join(pose_context.get('errors', [])) or 'none'}
Stability: {pose_context.get('stability', 0):.0%}

Provide brief feedback on their form."""

        await self._send_message(context_text, message_type="pose_analysis")
        
    async def send_user_message(self, text: str, pose_context: Optional[Dict] = None):
        """Send user speech/text to Gemini"""
        if not self.is_active:
            return
        
        message = f"User said: {text}"
        
        if pose_context and pose_context.get("pose") != "unknown":
            message += f"\n\nCurrent pose context:\nPose: {pose_context.get('pose')}\nErrors: {', '.join(pose_context.get('errors', [])) or 'none'}"
        
        await self._send_message(message, message_type="user_speech")
        
    async def _send_message(self, content: str, message_type: str = "user"):
        """Internal method to send message to Gemini"""
        try:
            # Add to conversation history
            self.conversation_history.append({
                "role": "user",
                "content": content
            })
            
            # Prepare request
            headers = {
                "Content-Type": "application/json"
            }
            
            # Build conversation for Gemini
            contents = []
            for msg in self.conversation_history[1:]:  # Skip system message
                role = "user" if msg["role"] in ["user", "system"] else "model"
                contents.append({
                    "role": role,
                    "parts": [{"text": msg["content"]}]
                })
            
            payload = {
                "contents": contents,
                "generationConfig": {
                    "temperature": 0.7,
                    "maxOutputTokens": 150,
                    "topP": 0.8,
                    "topK": 10
                }
            }
            
            # Make streaming request
            url = f"{self.api_url}?key={self.api_key}"
            
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, headers=headers) as response:
                    full_text = ""
                    
                    async for line in response.content:
                        if line:
                            try:
                                line_text = line.decode('utf-8').strip()
                                if line_text.startswith('data: '):
                                    line_text = line_text[6:]
                                
                                if line_text:
                                    data = json.loads(line_text)
                                    
                                    if 'candidates' in data:
                                        for candidate in data['candidates']:
                                            if 'content' in candidate:
                                                parts = candidate['content'].get('parts', [])
                                                for part in parts:
                                                    if 'text' in part:
                                                        text_chunk = part['text']
                                                        full_text += text_chunk
                                                        
                                                        # Put in queue for streaming
                                                        await self.response_queue.put({
                                                            "text": text_chunk,
                                                            "complete": False
                                                        })
                            except json.JSONDecodeError:
                                continue
                    
                    # Send completion signal
                    if full_text:
                        await self.response_queue.put({
                            "text": full_text,
                            "complete": True
                        })
                        
                        # Add to history
                        self.conversation_history.append({
                            "role": "assistant",
                            "content": full_text
                        })
                        
        except Exception as e:
            print(f"Error sending to Gemini: {e}")
            # Send error response
            await self.response_queue.put({
                "text": "I'm having trouble connecting. Please try again.",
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
                print(f"Error streaming response: {e}")
                break
    
    async def close_session(self):
        """Close Gemini session"""
        self.is_active = False
