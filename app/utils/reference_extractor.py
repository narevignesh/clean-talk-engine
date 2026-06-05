import json
import logging
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
from app.services.ffmpeg_service import FFmpegService
from app.config import settings

logger = logging.getLogger("clean-talk-backend.utils.reference_extractor")

def extract_speaker_references(video_id: str, aligned_words: List[Dict[str, Any]], audio_path: Path, temp_dir: Path) -> Dict[str, str]:
    """
    Finds a clean 5-10 second speech segment for each speaker in aligned_words,
    extracts it using FFmpeg, saves it, and writes speaker_map.json.
    """
    logger.info(f"Extracting speaker reference audios for Video ID: {video_id}")
    video_dir = temp_dir / video_id
    video_dir.mkdir(parents=True, exist_ok=True)
    
    speaker_words = {}
    for w in aligned_words:
        spk = w.get("speaker", "SPEAKER_00")
        if spk not in speaker_words:
            speaker_words[spk] = []
        speaker_words[spk].append(w)
        
    speaker_map = {}
    
    for spk, words in speaker_words.items():
        logger.info(f"Processing speaker: {spk} with {len(words)} words.")
        
        words.sort(key=lambda w: w["start"])
        
        segments = []
        current_seg = []
        for w in words:
            if not current_seg:
                current_seg.append(w)
            else:
                if w["start"] - current_seg[-1]["end"] < 1.0:
                    current_seg.append(w)
                else:
                    segments.append(current_seg)
                    current_seg = [w]
        if current_seg:
            segments.append(current_seg)
            
        candidates = []
        for seg in segments:
            seg_start = seg[0]["start"]
            seg_end = seg[-1]["end"]
            dur = seg_end - seg_start
            
            confidences = [w.get("confidence", 1.0) for w in seg]
            avg_conf = np.mean(confidences) if confidences else 1.0
            
            candidates.append({
                "start": seg_start,
                "end": seg_end,
                "duration": dur,
                "avg_confidence": avg_conf,
                "words": seg
            })
            
        good_candidates = [c for c in candidates if 5.0 <= c["duration"] <= 12.0]
        
        best_candidate = None
        if good_candidates:
            good_candidates.sort(key=lambda c: (-c["avg_confidence"], abs(c["duration"] - 8.0)))
            best_candidate = good_candidates[0]
            logger.info(f"Found ideal single segment for {spk}: {best_candidate['start']:.2f}s - {best_candidate['end']:.2f}s (dur={best_candidate['duration']:.2f}s)")
        else:
            long_candidates = [c for c in candidates if c["duration"] > 12.0]
            if long_candidates:
                long_candidates.sort(key=lambda c: -c["avg_confidence"])
                c = long_candidates[0]
                best_candidate = {
                    "start": c["start"],
                    "end": c["start"] + 8.0,
                    "duration": 8.0,
                    "avg_confidence": c["avg_confidence"]
                }
                logger.info(f"Found long segment for {spk}, cropping to 8s: {best_candidate['start']:.2f}s - {best_candidate['end']:.2f}s")
                
        ref_filename = f"reference_{spk}.wav"
        ref_path = video_dir / ref_filename
        
        try:
            import wave
            with wave.open(str(audio_path), 'rb') as wf:
                total_dur = wf.getnframes() / float(wf.getframerate())
        except Exception:
            total_dur = 999.0

        if best_candidate:
            FFmpegService.extract_audio_segment(
                audio_path,
                ref_path,
                best_candidate["start"],
                best_candidate["duration"]
            )
        else:
            candidates.sort(key=lambda c: -c["duration"])
            
            collected = []
            total_dur_collected = 0.0
            for c in candidates:
                collected.append(c)
                total_dur_collected += c["duration"]
                if total_dur_collected >= 5.0:
                    break
                    
            if not collected:
                logger.warning(f"No speech found for speaker {spk}. Extracting default fallback reference.")
                FFmpegService.extract_audio_segment(audio_path, ref_path, 0.0, min(5.0, total_dur))
            elif len(collected) == 1:
                FFmpegService.extract_audio_segment(audio_path, ref_path, collected[0]["start"], min(collected[0]["duration"], total_dur - collected[0]["start"]))
            else:
                slice_paths = []
                for s_idx, c in enumerate(collected):
                    slice_path = video_dir / f"ref_slice_{spk}_{s_idx}.wav"
                    FFmpegService.extract_audio_segment(audio_path, slice_path, c["start"], min(c["duration"], total_dur - c["start"]))
                    slice_paths.append(slice_path)
                    
                filter_str = "".join([f"[{i}:a]" for i in range(len(slice_paths))]) + f"concat=n={len(slice_paths)}:v=0:a=1[out]"
                cmd_concat = [settings.FFMPEG_PATH, "-y"]
                for sp in slice_paths:
                    cmd_concat.extend(["-i", str(sp)])
                cmd_concat.extend(["-filter_complex", filter_str, "-map", "[out]", str(ref_path)])
                
                import subprocess
                subprocess.run(cmd_concat, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
                
                for sp in slice_paths:
                    if sp.exists():
                        sp.unlink()
                        
        speaker_map[spk] = ref_filename
        logger.info(f"Reference audio created for speaker {spk}: {ref_path.name}")
        
    map_path = video_dir / "speaker_map.json"
    with open(map_path, "w", encoding="utf-8") as f:
        json.dump(speaker_map, f, indent=2)
        
    logger.info(f"Speaker-to-reference map saved to {map_path}")
    return speaker_map
