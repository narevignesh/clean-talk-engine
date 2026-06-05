import logging
import torch
import soundfile as sf
from pathlib import Path
from typing import List, Dict, Any
from app.config import settings

logger = logging.getLogger("clean-talk-backend.silero_service")

class SileroService:
    """
    Voice Activity Detection (VAD) service that uses local Silero VAD to detect
    exact active speech boundaries and silent intervals.
    """
    _model_instance = None
    _utils_instance = None

    def __init__(self):
        self.device = settings.DEVICE

    def _get_model(self):
        """
        Loads the Silero VAD model and helper utilities.
        """
        if SileroService._model_instance is None:
            try:
                logger.info("Loading Silero VAD model from local silero_vad package...")
                from silero_vad import load_silero_vad, get_speech_timestamps, read_audio
                
                model = load_silero_vad()
                utils = (get_speech_timestamps, None, read_audio, None, None)
                
                SileroService._model_instance = model
                SileroService._utils_instance = utils
                logger.info("Silero VAD model loaded successfully from installed package.")
            except Exception as pkg_err:
                logger.warning(f"Failed to load via local silero_vad package ({pkg_err}). Falling back to torch.hub...")
                try:
                    model, utils = torch.hub.load(
                        repo_or_dir='snakers4/silero-vad',
                        model='silero_vad',
                        force_reload=False,
                        trust_repo=True
                    )
                    SileroService._model_instance = model
                    SileroService._utils_instance = utils
                    logger.info("Silero VAD model loaded successfully via torch.hub.")
                except Exception as hub_err:
                    logger.exception(f"Failed to load Silero VAD model: {hub_err}")
                    raise RuntimeError(f"Silero VAD model initialization failed: {str(hub_err)}")

        return SileroService._model_instance, SileroService._utils_instance

    def get_speech_segments(self, audio_path: Path) -> List[Dict[str, float]]:
        """
        Detects active speech segments in a 16kHz mono WAV audio file.
        Returns a list of dictionaries with 'start' and 'end' in seconds.
        """
        logger.info(f"Running VAD on {audio_path.name}...")
        try:
            model, utils = self._get_model()
            (get_speech_timestamps, _, read_audio, _, _) = utils

            wav = read_audio(str(audio_path), sampling_rate=16000)

            speech_timestamps = get_speech_timestamps(
                wav,
                model,
                sampling_rate=16000,
                threshold=0.5,
                min_silence_duration_ms=300
            )

            segments = []
            for ts in speech_timestamps:
                segments.append({
                    "start": round(ts["start"] / 16000.0, 3),
                    "end": round(ts["end"] / 16000.0, 3)
                })

            logger.info(f"Silero VAD identified {len(segments)} speech segments.")
            return segments
        except Exception as e:
            logger.exception(f"Silero VAD execution failed: {e}")
            raise RuntimeError(f"VAD speech segments detection failed: {str(e)}")
