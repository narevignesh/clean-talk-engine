import logging
from pathlib import Path
from typing import List, Dict, Any

from app.config import settings
from app.utils.memory import clear_gpu_memory

logger = logging.getLogger("clean-talk-backend.whisper_service")

class WhisperService:
    _model_instance = None

    def __init__(self):
        self.model_size = settings.WHISPER_MODEL_SIZE
        self.device = settings.DEVICE
        self.compute_type = settings.WHISPER_COMPUTE_TYPE
        
    def transcribe(self, audio_path: Path) -> tuple[List[Dict[str, Any]], str]:
        """
        Transcribes the given audio file using faster-whisper and extracts word-level timestamps.
        Caches the model instance in memory to avoid reload latency on future calls.
        """
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            logger.error("faster-whisper library is not installed. Please check requirements.txt.")
            raise RuntimeError("faster-whisper is not installed.")

        if WhisperService._model_instance is None:
            try:
                logger.info(f"Attempting to load Whisper model '{self.model_size}' locally (offline-first)...")
                WhisperService._model_instance = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                    download_root=str(settings.MODELS_DIR),
                    local_files_only=True
                )
                logger.info("Successfully loaded Whisper model from local cache!")
            except Exception as e:
                logger.info(f"Local Whisper model not found or check failed ({e}). Downloading from HF Hub...")
                WhisperService._model_instance = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                    download_root=str(settings.MODELS_DIR),
                    local_files_only=False
                )
                logger.info("Whisper model downloaded and loaded successfully!")
        else:
            logger.info(f"Using cached Whisper model '{self.model_size}' on '{self.device}'...")
            
        model = WhisperService._model_instance
        logger.info(f"Transcribing audio file: {audio_path}...")
        
        segments, info = model.transcribe(
            str(audio_path),
            beam_size=5,
            word_timestamps=True
        )
        
        logger.info(f"Detected language: {info.language} with probability {info.language_probability:.2f}")
        
        words_list = []
        word_counter = 1
        
        for segment in segments:
            if segment.words:
                for word in segment.words:
                    clean_text = word.word.strip()
                    words_list.append({
                        "id": word_counter,
                        "text": clean_text,
                        "start": round(word.start, 3),
                        "end": round(word.end, 3),
                        "confidence": round(word.probability, 3)
                    })
                    word_counter += 1
            else:
                logger.warning(f"Segment starting at {segment.start:.2f} has no word-level timestamps.")
        
        logger.info(f"Transcription completed. Extracted {len(words_list)} words.")
        return words_list, info.language
