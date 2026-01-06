# main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

app = FastAPI(title="AI Yoga Coach API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from src.websocket import router as ws_router
app.include_router(ws_router)

@app.get("/")
async def root():
    return {
        "status": "AI Yoga Coach API Running",
        "version": "1.0.0",
        "endpoints": {
            "websocket": "/ws/coach/{session_id}",
            "health": "/health"
        }
    }

@app.get("/health")
async def health():
    from src.websocket import sessions
    return {
        "status": "healthy",
        "active_sessions": len(sessions)
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)