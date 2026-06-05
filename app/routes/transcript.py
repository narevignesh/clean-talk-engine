import json
import logging
from pathlib import Path
from fastapi import APIRouter, HTTPException

from app.config import settings
from app.services.whisper_service import WhisperService
from app.services.pyannote_service import PyannoteService

logger = logging.getLogger("clean-talk-backend.routes.transcript")
router = APIRouter()

# Instantiate services
whisper_service = WhisperService()
pyannote_service = PyannoteService()

@router.post("/transcript/{video_id}")
async def generate_transcript(video_id: str):
    """
    Endpoint to generate the transcript for an uploaded video.
    Runs speech-to-text with word-level timestamps and speaker diarization,
    aligns the results, saves it as JSON, and returns it.
    """
    logger.info(f"Received transcript generation request for Video ID: {video_id}")
    
    video_dir = settings.TEMP_DIR / video_id
    audio_path = video_dir / "original_audio.wav"
    transcript_path = video_dir / "transcript.json"
    
    if not video_dir.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Video folder for ID {video_id} not found."
        )
    if not audio_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Original audio track is missing. Please re-upload the video."
        )
        
    try:
        logger.info("Starting word-level Whisper transcription...")
        words, detected_language = whisper_service.transcribe(audio_path)
        
        if not words:
            logger.warning("No words detected in the audio file.")
            words = [{"id": 1, "text": "", "start": 0.0, "end": 1.0, "confidence": 1.0}]
            
        logger.info("Starting Pyannote speaker diarization...")
        diarization_segments = pyannote_service.diarize(audio_path)
        
        aligned_words = pyannote_service.align_words_with_speakers(words, diarization_segments)
        
        logger.info(f"Saving transcript to {transcript_path}...")
        with open(transcript_path, "w", encoding="utf-8") as f:
            json.dump({
                "language": detected_language,
                "words": aligned_words
            }, f, indent=2, ensure_ascii=False)
            
        logger.info("Extracting speaker reference audios...")
        try:
            from app.utils.reference_extractor import extract_speaker_references
            extract_speaker_references(video_id, aligned_words, audio_path, settings.TEMP_DIR)
        except Exception as ref_err:
            logger.error(f"Failed to extract speaker references: {ref_err}", exc_info=True)
            
        logger.info("Transcription and speaker alignment completed successfully.")
        return {"words": aligned_words}
        
    except Exception as e:
        logger.exception(f"Transcript generation failed for video {video_id}")
        raise HTTPException(
            status_code=500,
            detail=f"Transcription failed: {str(e)}"
        )
