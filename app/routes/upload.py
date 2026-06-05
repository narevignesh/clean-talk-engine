import logging
import uuid
from pathlib import Path
from fastapi import APIRouter, File, UploadFile, HTTPException

from app.config import settings
from app.services.ffmpeg_service import FFmpegService

logger = logging.getLogger("clean-talk-backend.routes.upload")
router = APIRouter()

@router.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    """
    Endpoint to upload a video.
    Saves the video file locally and extracts its audio track into a 16kHz mono WAV format.
    """
    logger.info(f"Received video upload request for file: {file.filename}")
    
    if not file.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format. Allowed formats: mp4, avi, mov, mkv."
        )
        
    try:
        video_id = str(uuid.uuid4().hex[:12])
        video_dir = settings.TEMP_DIR / video_id
        video_dir.mkdir(parents=True, exist_ok=True)
        
        ext = Path(file.filename).suffix
        original_video_path = video_dir / f"original_video{ext}"
        original_audio_path = video_dir / "original_audio.wav"
        
        logger.info(f"Saving uploaded video to {original_video_path}...")
        with open(original_video_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
            
        logger.info("Extracting audio from uploaded video...")
        FFmpegService.extract_audio(original_video_path, original_audio_path)
        
        logger.info(f"Upload successfully processed. Video ID: {video_id}")
        return {
            "video_id": video_id,
            "filename": file.filename,
            "video_path": str(original_video_path),
            "audio_path": str(original_audio_path)
        }
        
    except Exception as e:
        logger.exception("Failed to process video upload")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")
