import logging
import subprocess
import json
from pathlib import Path
from app.config import settings

logger = logging.getLogger("clean-talk-backend.ffmpeg_service")

class FFmpegService:
    @staticmethod
    def extract_audio(video_path: Path, output_audio: Path) -> Path:
        """
        Extracts the audio track from the video and converts it into a 22050Hz mono WAV format.
        """
        logger.info(f"Extracting audio track from {video_path} to {output_audio}...")
        cmd = [
            settings.FFMPEG_PATH, "-y",
            "-i", str(video_path),
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "22050",
            "-ac", "1",
            str(output_audio)
        ]
        try:
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            logger.info("Audio track extracted successfully.")
            return output_audio
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg audio extraction failed: {e.stderr.decode('utf-8', errors='ignore')}")
            raise RuntimeError(f"FFmpeg audio extraction error: {e.stderr.decode('utf-8', errors='ignore')}")

    @staticmethod
    def extract_audio_segment(input_audio: Path, output_segment: Path, start_time: float, duration: float) -> Path:
        """
        Extracts a specific audio segment from start_time with a given duration.
        """
        logger.info(f"Extracting audio segment {start_time}s (duration: {duration}s) from {input_audio}...")
        cmd = [
            settings.FFMPEG_PATH, "-y",
            "-i", str(input_audio),
            "-ss", str(start_time),
            "-t", str(duration),
            "-acodec", "pcm_s16le",
            str(output_segment)
        ]
        try:
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            return output_segment
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg audio segment extraction failed: {e.stderr.decode('utf-8', errors='ignore')}")
            raise RuntimeError(f"FFmpeg audio segment extraction error: {e.stderr.decode('utf-8', errors='ignore')}")

    @staticmethod
    def extract_video_segment(video_path: Path, output_segment: Path, start_time: float, end_time: float, accurate: bool = False) -> Path:
        """
        Slices a video segment from start_time to end_time.
        If accurate is True, re-encodes the video (without audio) to guarantee frame-accurate cuts.
        Otherwise, uses zero re-encoding copy (very fast).
        """
        duration = end_time - start_time
        logger.info(f"Extracting video segment from {video_path} ({start_time}s -> {end_time}s, accurate={accurate})...")
        
        if accurate:
            # Re-encode video stream only (-an to remove audio) at ultrafast preset to keep it very fast
            cmd = [
                settings.FFMPEG_PATH, "-y",
                "-ss", str(start_time),
                "-t", str(duration),
                "-i", str(video_path),
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-crf", "22",
                "-an",
                str(output_segment)
            ]
        else:
            cmd = [
                settings.FFMPEG_PATH, "-y",
                "-ss", str(start_time),
                "-t", str(duration),
                "-i", str(video_path),
                "-c", "copy",
                str(output_segment)
            ]
        try:
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            logger.info(f"Successfully extracted video segment to {output_segment}")
            return output_segment
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg video segment extraction failed: {e.stderr.decode('utf-8', errors='ignore')}")
            raise RuntimeError(f"FFmpeg video extraction error: {e.stderr.decode('utf-8', errors='ignore')}")

    @staticmethod
    def get_video_dimensions(video_path: Path) -> tuple:
        """
        Probes video dimensions using ffprobe. Returns (width, height).
        """
        try:
            cmd = [
                settings.FFPROBE_PATH,
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "json",
                str(video_path)
            ]
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
            data = json.loads(result.stdout)
            width = data["streams"][0]["width"]
            height = data["streams"][0]["height"]
            return width, height
        except Exception as e:
            logger.error(f"Failed to probe video dimensions for {video_path}: {str(e)}")
            return 1920, 1080
