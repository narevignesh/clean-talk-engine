import json
import logging
import subprocess
import shutil
import wave
from pathlib import Path
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config import settings
from app.services.ffmpeg_service import FFmpegService
from app.services.silero_service import SileroService

logger = logging.getLogger("clean-talk-backend.routes.clean_talk")
router = APIRouter()

# Instantiate services
silero_service = SileroService()

class CleanTalkRequest(BaseModel):
    video_id: str = Field(..., description="Unique ID of the uploaded video")

@router.post("/process")
async def clean_talk_process(request: CleanTalkRequest):
    """
    Feature 2: Clean Talk Engine.
    Detects and removes filler words, stutters, false starts, and dead air (silences),
    stitches the remaining audio/video keeps, and outputs the cleaned video.
    """
    video_id = request.video_id
    logger.info(f"Feature 2 Process: Video ID={video_id}")
    
    video_dir = settings.TEMP_DIR / video_id
    audio_path = video_dir / "original_audio.wav"
    transcript_path = video_dir / "transcript.json"
    
    if not video_dir.exists():
        raise HTTPException(status_code=404, detail="Video workspace directory not found.")
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Original audio track not found.")
    if not transcript_path.exists():
        raise HTTPException(status_code=400, detail="Transcript missing. Please generate it first.")
        
    try:
        # 1. Load transcript
        with open(transcript_path, "r", encoding="utf-8") as f:
            transcript_data = json.load(f)
            
        words = transcript_data.get("words", [])
        
        # 2. Get total audio duration
        try:
            with wave.open(str(audio_path), 'rb') as wf:
                total_dur = wf.getnframes() / float(wf.getframerate())
        except Exception:
            total_dur = 100.0
            
        removals = [] # List of tuples: (start, end)
        
        # A. Detect Filler Words ("um", "uh", "like", "you know")
        idx = 0
        while idx < len(words):
            w = words[idx]
            text_clean = w["text"].lower().strip(".,?!\"' ")
            if text_clean in ["um", "uh", "like"]:
                removals.append((w["start"], w["end"]))
                logger.info(f"Detected filler word '{text_clean}' at {w['start']:.2f}s -> {w['end']:.2f}s")
            elif text_clean == "you" and idx < len(words) - 1:
                next_w = words[idx + 1]
                next_clean = next_w["text"].lower().strip(".,?!\"' ")
                if next_clean == "know":
                    removals.append((w["start"], next_w["end"]))
                    logger.info(f"Detected filler phrase 'you know' at {w['start']:.2f}s -> {next_w['end']:.2f}s")
                    idx += 1
            idx += 1
            
        # B. Detect Repeated Words (Stutters)
        for i in range(len(words) - 1):
            w1 = words[i]
            w2 = words[i+1]
            txt1 = w1["text"].lower().strip(".,?!\"' ")
            txt2 = w2["text"].lower().strip(".,?!\"' ")
            if txt1 == txt2 and (w2["start"] - w1["end"]) < 0.5:
                # Remove the first word (the stutter)
                removals.append((w1["start"], w1["end"]))
                logger.info(f"Detected repeated word stutter '{txt1}' at {w1['start']:.2f}s -> {w1['end']:.2f}s")

        # C. Detect False Starts
        turns = []
        current_turn = []
        for w in words:
            if not current_turn:
                current_turn.append(w)
            else:
                if w["speaker"] == current_turn[-1]["speaker"] and (w["start"] - current_turn[-1]["end"]) < 1.5:
                    current_turn.append(w)
                else:
                    turns.append(current_turn)
                    current_turn = [w]
        if current_turn:
            turns.append(current_turn)
            
        for turn in turns:
            for i in range(len(turn) - 1):
                w = turn[i]
                next_w = turn[i+1]
                if (next_w["start"] - w["end"]) > 0.7:
                    words_before_pause = i + 1
                    if words_before_pause <= 2:
                        start_fs = turn[0]["start"]
                        end_fs = w["end"]
                        removals.append((start_fs, end_fs))
                        logger.info(f"Detected false start at {start_fs:.2f}s -> {end_fs:.2f}s")
                        break

        # D. Detect Dead Air (Silences) using Silero VAD
        try:
            speech_segments = silero_service.get_speech_segments(audio_path)
            
            current_time = 0.0
            for seg in speech_segments:
                start = seg["start"]
                if (start - current_time) > 0.5:
                    removals.append((current_time, start))
                    logger.info(f"Detected dead air segment at {current_time:.2f}s -> {start:.2f}s")
                current_time = max(current_time, seg["end"])
            if (total_dur - current_time) > 0.5:
                removals.append((current_time, total_dur))
                logger.info(f"Detected trailing dead air segment at {current_time:.2f}s -> {total_dur:.2f}s")
        except Exception as e:
            logger.warning(f"VAD dead air detection failed: {e}. Falling back to gaps in transcript.")
            current_time = 0.0
            for w in words:
                if (w["start"] - current_time) > 0.6:
                    removals.append((current_time, w["start"]))
                current_time = max(current_time, w["end"])
            if (total_dur - current_time) > 0.6:
                removals.append((current_time, total_dur))

        # E. Merge overlapping removal segments
        removals.sort(key=lambda r: r[0])
        merged_removals = []
        for start, end in removals:
            if not merged_removals:
                merged_removals.append([start, end])
            else:
                last_start, last_end = merged_removals[-1]
                if start <= last_end:
                    merged_removals[-1][1] = max(last_end, end)
                else:
                    merged_removals.append([start, end])
                    
        # F. Compute Keep Segments
        keeps = []
        current_time = 0.0
        for start, end in merged_removals:
            if (start - current_time) > 0.05:
                keeps.append({"start": current_time, "end": start})
            current_time = max(current_time, end)
        if (total_dur - current_time) > 0.05:
            keeps.append({"start": current_time, "end": total_dur})
            
        logger.info(f"Planned {len(keeps)} keeps after removing fillers, stutters, and silences.")
        
        # Locate original video
        original_video_path = None
        for file in video_dir.iterdir():
            if file.name.startswith("original_video") and file.suffix in [".mp4", ".mov", ".avi", ".mkv"]:
                original_video_path = file
                break
                
        if not original_video_path:
            raise ValueError("Original video file not found.")
            
        if not keeps:
            logger.warning("Cleaning resulted in an empty keep plan! Bypassing removals.")
            keeps = [{"start": 0.0, "end": total_dur}]

        # G. Slice keeps and losslessly concatenate
        audio_keeps = []
        video_keeps = []
        
        for idx, keep in enumerate(keeps):
            s = keep["start"]
            e = keep["end"]
            dur = e - s
            
            temp_audio_keep = video_dir / f"keep_audio_{idx}.wav"
            temp_video_keep = video_dir / f"keep_video_{idx}.mp4"
            
            FFmpegService.extract_audio_segment(audio_path, temp_audio_keep, s, dur)
            FFmpegService.extract_video_segment(original_video_path, temp_video_keep, s, e, accurate=True)
            
            audio_keeps.append(temp_audio_keep)
            video_keeps.append(temp_video_keep)

        list_video_path = video_dir / "concat_list_video.txt"
        list_audio_path = video_dir / "concat_list_audio.txt"
        
        with open(list_video_path, "w", encoding="utf-8") as f:
            for vk in video_keeps:
                f.write(f"file '{vk.name}'\n")
                
        with open(list_audio_path, "w", encoding="utf-8") as f:
            for ak in audio_keeps:
                f.write(f"file '{ak.name}'\n")
 
        temp_video_stitched = video_dir / "stitched_video_temp.mp4"
        temp_audio_stitched = video_dir / "stitched_audio_temp.wav"
        
        cmd_concat_v = [
            settings.FFMPEG_PATH, "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_video_path),
            "-c", "copy",
            str(temp_video_stitched)
        ]
        subprocess.run(cmd_concat_v, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        
        cmd_concat_a = [
            settings.FFMPEG_PATH, "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_audio_path),
            "-c", "copy",
            str(temp_audio_stitched)
        ]
        subprocess.run(cmd_concat_a, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

        cleaned_video_name = f"{video_id}_cleaned.mp4"
        final_video_path = settings.OUTPUT_DIR / cleaned_video_name
        
        cmd_merge = [
            settings.FFMPEG_PATH, "-y",
            "-i", str(temp_video_stitched),
            "-i", str(temp_audio_stitched),
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            str(final_video_path)
        ]
        subprocess.run(cmd_merge, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        
        for f in audio_keeps + video_keeps + [temp_video_stitched, temp_audio_stitched, list_video_path, list_audio_path]:
            if f.exists():
                f.unlink()
                
        logger.info(f"Clean Talk processing finished. Output saved to: {final_video_path}")
        return {
            "video_path": f"outputs/{cleaned_video_name}"
        }
        
    except Exception as e:
        logger.exception("Clean Talk processing failed")
        raise HTTPException(status_code=500, detail=f"Clean Talk failed: {str(e)}")
