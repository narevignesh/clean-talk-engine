import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("clean-talk-backend")

app = FastAPI(
    title=settings.APP_NAME,
    description="Standalone Microservice for Feature 2: Clean Talk Engine",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Import routes
from app.routes.upload import router as upload_router
from app.routes.transcript import router as transcript_router
from app.routes.clean_talk import router as clean_talk_router

# Register routers
app.include_router(upload_router, tags=["Upload"])
app.include_router(transcript_router, tags=["Transcript"])
app.include_router(clean_talk_router, prefix="/clean-talk", tags=["Clean Talk"])

@app.get("/")
async def root():
    return {
        "status": "online",
        "service": settings.APP_NAME,
        "endpoints": {
            "upload": "/upload (POST)",
            "transcript": "/transcript/{video_id} (POST)",
            "clean_talk": "/clean-talk/process (POST)"
        }
    }
