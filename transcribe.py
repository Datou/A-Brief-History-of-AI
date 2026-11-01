import sys
import subprocess
import os
from faster_whisper import WhisperModel

video_path = r"C:\Users\doggi\Downloads\38348392227-1-192.mp4"
output_txt = r"D:\brilliant\transcript.txt"
output_srt = r"D:\brilliant\transcript.srt"
audio_path = r"D:\brilliant\temp_audio.wav"

def format_time(seconds):
    """Format seconds to HH:MM:SS"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def format_srt_time(seconds):
    """Format seconds to SRT timestamp HH:MM:SS,mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

# Step 1: Extract audio from video (16kHz mono, ideal for Whisper)
print("Step 1: Extracting audio from video...")
result = subprocess.run([
    "ffmpeg", "-y", "-i", video_path,
    "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
    audio_path
], check=True, capture_output=True, text=True)
print("Audio extracted.")

# Step 2: Transcribe using faster-whisper
# Use "medium" model for good balance of accuracy and speed
model_size = "medium"  # Options: tiny, base, small, medium, large-v3

print(f"Step 2: Loading Whisper model '{model_size}'...")
# Run on GPU with float16 for speed
model = WhisperModel(model_size, device="cuda", compute_type="float16")

print("Step 3: Transcribing (this may take a while for 83 min video)...")
segments, info = model.transcribe(
    audio_path,
    beam_size=5,
    language=None,  # auto-detect
    vad_filter=True,  # filter out silence
    vad_parameters=dict(min_silence_duration_ms=500),
)

print(f"Detected language: {info.language} (probability: {info.language_probability:.2f})")
print(f"Duration: {info.duration:.1f} seconds")

# Step 3: Write results
all_text = []
with open(output_srt, "w", encoding="utf-8") as srt_file:
    srt_index = 1
    for segment in segments:
        start = segment.start
        end = segment.end
        text = segment.text.strip()
        
        # Write plain text
        all_text.append(f"[{format_time(start)} -> {format_time(end)}] {text}")
        
        # Write SRT subtitle format
        srt_file.write(f"{srt_index}\n")
        srt_file.write(f"{format_srt_time(start)} --> {format_srt_time(end)}\n")
        srt_file.write(f"{text}\n\n")
        srt_index += 1
        
        # Progress indicator
        if srt_index % 100 == 0:
            print(f"  Processed {srt_index} segments... [{format_time(start)}]")

print(f"Total segments: {srt_index - 1}")

# Write plain text transcript
with open(output_txt, "w", encoding="utf-8") as f:
    f.write("\n".join(all_text))

# Clean up temp audio
os.remove(audio_path)

print(f"\nDone! Transcript saved to:")
print(f"  Plain text: {output_txt}")
print(f"  SRT subtitles: {output_srt}")
