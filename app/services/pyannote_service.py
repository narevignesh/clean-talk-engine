import os
import logging
from pathlib import Path
from typing import List, Dict, Any
import torch

# Force disable pyannote telemetry metrics globally
os.environ["PYANNOTE_METRICS_ENABLED"] = "false"

# Dynamically patch DummyAudioDecoder into pyannote.audio.core.io to prevent NameError on Windows
try:
    import pyannote.audio.core.io as pyannote_io
    if not hasattr(pyannote_io, "AudioDecoder"):
        class DummyAudioStreamMetadata:
            duration_seconds_from_header = 0.0
            sample_rate = 16000
            
        class DummyAudioDecoder:
            def __init__(self, *args, **kwargs):
                pass
            @property
            def metadata(self):
                return DummyAudioStreamMetadata()
                
        pyannote_io.AudioDecoder = DummyAudioDecoder
        pyannote_io.AudioStreamMetadata = DummyAudioStreamMetadata
except Exception:
    pass

from app.config import settings
from app.utils.memory import clear_gpu_memory

logger = logging.getLogger("clean-talk-backend.pyannote_service")

class PyannoteService:
    _pipeline_instance = None

    def __init__(self):
        self.pipeline_name = settings.DIARIZATION_MODEL
        self.hf_token = settings.HF_TOKEN
        self.device = settings.DEVICE

    def diarize(self, audio_path: Path) -> List[Dict[str, Any]]:
        """
        Runs pyannote.audio speaker diarization on the extracted 16kHz WAV file.
        Returns a list of speaker segments, each with start, end, and speaker_id.
        Caches the pipeline instance to avoid reload latency on future calls.
        """
        if not self.hf_token:
            logger.warning(
                "Hugging Face Token (HF_TOKEN) is not set in config/environment. "
                "Pyannote requires a valid token and user agreement. Falling back to single-speaker tag."
            )
            return [{"start": 0.0, "end": 9999.0, "speaker": "SPEAKER_00"}]

        try:
            from pyannote.audio import Pipeline
        except ImportError:
            logger.error("pyannote.audio library is not installed. Please check requirements.txt.")
            raise RuntimeError("pyannote.audio is not installed.")

        try:
            if PyannoteService._pipeline_instance is None:
                if self.hf_token:
                    os.environ["HUGGING_FACE_HUB_TOKEN"] = self.hf_token

                def _load_pipeline_helper():
                    try:
                        return Pipeline.from_pretrained(
                            self.pipeline_name,
                            token=self.hf_token
                        )
                    except TypeError as te:
                        if "unexpected keyword argument 'token'" in str(te):
                            logger.info("Fallback: using use_auth_token parameter for older pyannote.audio versions.")
                            return Pipeline.from_pretrained(
                                self.pipeline_name,
                                use_auth_token=self.hf_token
                            )
                        raise te

                try:
                    logger.info(f"Attempting to load Pyannote pipeline '{self.pipeline_name}' locally (offline-first)...")
                    os.environ["HF_HUB_OFFLINE"] = "1"
                    pipeline = _load_pipeline_helper()
                    logger.info("Successfully loaded Pyannote pipeline from local cache!")
                except Exception as e:
                    logger.info(f"Local Pyannote cache check failed ({e}). Loading from Hugging Face online...")
                    if "HF_HUB_OFFLINE" in os.environ:
                        del os.environ["HF_HUB_OFFLINE"]
                    pipeline = _load_pipeline_helper()
                
                if pipeline is None:
                    raise ValueError("Pipeline could not be loaded. Check token permissions.")
                    
                if self.device == "cuda" and torch.cuda.is_available():
                    logger.info("Moving Pyannote pipeline to CUDA GPU...")
                    pipeline.to(torch.device("cuda"))
                else:
                    logger.info("Running Pyannote pipeline on CPU.")
                PyannoteService._pipeline_instance = pipeline
            else:
                logger.info(f"Using cached Pyannote Diarization Pipeline '{self.pipeline_name}'...")
                
            pipeline = PyannoteService._pipeline_instance
            
            try:
                import soundfile as sf
                logger.info(f"Preloading audio track using soundfile: {audio_path}...")
                data, sample_rate = sf.read(str(audio_path))
                
                waveform = torch.tensor(data, dtype=torch.float32)
                if waveform.ndim == 1:
                    waveform = waveform.unsqueeze(0)
                else:
                    waveform = waveform.t()
                    
                audio_data = {
                    "waveform": waveform,
                    "sample_rate": sample_rate
                }
            except Exception as e:
                logger.warning(f"Failed to preload audio with soundfile ({e}). Passing file path directly...")
                audio_data = str(audio_path)

            logger.info(f"Running speaker diarization...")
            diarization = pipeline(audio_data)
            
            if hasattr(diarization, "speaker_diarization"):
                annotation = diarization.speaker_diarization
            else:
                annotation = diarization

            segments = []
            for turn, _, speaker in annotation.itertracks(yield_label=True):
                segments.append({
                    "start": round(turn.start, 3),
                    "end": round(turn.end, 3),
                    "speaker": speaker
                })
                
            logger.info(f"Speaker diarization finished. Identified {len(segments)} segments.")
            return segments

        except Exception as e:
            logger.warning(f"Error occurred during Pyannote Diarization: {e}. Defaulting to single-speaker tag.")
            return [{"start": 0.0, "end": 9999.0, "speaker": "SPEAKER_00"}]
            
    @staticmethod
    def align_words_with_speakers(words: List[Dict[str, Any]], diarization_segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Aligns word-level timestamps from Whisper with Pyannote speaker segments.
        Each word gets tagged with the speaker that is active during its start-end interval.
        """
        logger.info("Aligning transcript words with speaker segments...")
        
        aligned_words = []
        for word in words:
            word_start = word["start"]
            word_end = word["end"]
            word_mid = (word_start + word_end) / 2.0
            
            assigned_speaker = "SPEAKER_00"
            max_overlap = -1.0
            
            for segment in diarization_segments:
                seg_start = segment["start"]
                seg_end = segment["end"]
                
                overlap_start = max(word_start, seg_start)
                overlap_end = min(word_end, seg_end)
                overlap = overlap_end - overlap_start
                
                if overlap > 0 and overlap > max_overlap:
                    max_overlap = overlap
                    assigned_speaker = segment["speaker"]
                elif seg_start <= word_mid <= seg_end and max_overlap <= 0:
                    assigned_speaker = segment["speaker"]
            
            aligned_word = {
                "id": word["id"],
                "text": word["text"],
                "start": word_start,
                "end": word_end,
                "speaker": assigned_speaker
            }
            aligned_words.append(aligned_word)
            
        logger.info("Transcript word-speaker alignment completed.")
        return aligned_words
