import os
import re
import uuid
import shutil
import threading
import concurrent.futures
from typing import List, Dict, Any
from urllib.parse import urlparse
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel
import torch
import torchaudio
import yt_dlp

# Load demucs modules
from demucs.pretrained import get_model
from demucs.apply import apply_model
import demucs.apply

# Initialize FastAPI application
app = FastAPI(title="Stem Splitter API", version="1.0.0")

# Enable CORS for all origins (especially for local web developers)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared in-memory job database for stem separation
# Structure: { job_id: { "status": str, "progress": int, "message": str, "stems": List[str] } }
jobs: Dict[str, Dict[str, Any]] = {}

# Shared in-memory job database for URL downloads
# Structure: { job_id: { "job_id": str, "title": str, "artist": str, "duration_sec": int, "thumbnail": str, "file_path": str } }
url_jobs: Dict[str, Dict[str, Any]] = {}

# Shared in-memory database for URL download progress details
# Structure: { job_id: { "status": str, "progress": float, "message": str, "error": str | None, "file_path": str | None, "track_info": dict | None } }
download_jobs: Dict[str, Dict[str, Any]] = {}

# Make sure job workspace directories exist
JOBS_BASE_DIR = "/tmp/jobs"
os.makedirs(JOBS_BASE_DIR, exist_ok=True)

DOWNLOADS_BASE_DIR = "/tmp/downloads"
os.makedirs(DOWNLOADS_BASE_DIR, exist_ok=True)

# -------------------------------------------------------------------------
# Progress Patch for demucs.apply
# -------------------------------------------------------------------------
# Demucs uses tqdm to render CLI progress. We patch it to redirect chunk-based
# progress updates to the active worker thread's callback.
class ProgressTqdm:
    def __init__(self, iterable, *args, **kwargs):
        self.iterable = list(iterable)
        self.total = len(self.iterable)
        # Fetch progress callback from current thread
        self.callback = getattr(threading.current_thread(), "progress_callback", None)

    def __iter__(self):
        if self.callback:
            self.callback(0, self.total)
        for i, item in enumerate(self.iterable):
            yield item
            if self.callback:
                self.callback(i + 1, self.total)

# Intercept tqdm calls in demucs.apply
demucs.apply.tqdm.tqdm = ProgressTqdm


# -------------------------------------------------------------------------
# Demucs Audio Processor Worker
# -------------------------------------------------------------------------
def run_separation_task(job_id: str, input_path: str, model_name: str, requested_stems: List[str]):
    try:
        # Update progress: loading model
        jobs[job_id]["status"] = "processing"
        jobs[job_id]["message"] = "Loading separation model (this may take a moment first run)..."
        jobs[job_id]["progress"] = 5

        # Detect and assign processing device (MPS for Apple Silicon, CPU otherwise)
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"[{job_id}] Using hardware acceleration device: {device}")

        # Load demucs pretrained model
        model = get_model(model_name)
        model.to(device)
        model.eval()

        jobs[job_id]["message"] = "Loading audio file..."
        jobs[job_id]["progress"] = 10

        # Load audio using torchaudio
        wav, sr = torchaudio.load(input_path)

        # 1. Resample to 44100 Hz if needed
        if sr != 44100:
            print(f"[{job_id}] Resampling input audio from {sr}Hz to 44100Hz")
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=44100)
            wav = resampler(wav)

        # 2. Convert mono to stereo if needed, or truncate channels > 2
        if wav.shape[0] == 1:
            print(f"[{job_id}] Converting mono audio to stereo")
            wav = wav.repeat(2, 1)
        elif wav.shape[0] > 2:
            print(f"[{job_id}] Truncating audio to 2 stereo channels")
            wav = wav[:2, :]

        # 3. Setup progress callback on current thread
        current_thread = threading.current_thread()
        def progress_cb(current, total):
            if total > 0:
                percent = int(12 + (current / total) * 80)
                jobs[job_id]["progress"] = min(95, percent)
                jobs[job_id]["message"] = f"Separating audio sources... {percent}%"

        current_thread.progress_callback = progress_cb

        # 4. Perform Separation
        jobs[job_id]["message"] = "Separating audio sources... 12%"
        try:
            with torch.no_grad():
                # apply_model takes batch input: shape [1, channels, samples]
                # Returns tensor of shape [stems, channels, samples]
                sources = apply_model(model, wav.unsqueeze(0), device=device, split=True, progress=True)[0]
        except Exception as e:
            if device == "mps":
                print(f"[{job_id}] MPS separation failed: {e}. Falling back to CPU.")
                jobs[job_id]["message"] = "Retrying on CPU..."
                model.to("cpu")
                with torch.no_grad():
                    sources = apply_model(model, wav.to("cpu").unsqueeze(0), device="cpu", split=True, progress=True)[0]
            else:
                raise e

        # 5. Save separated wav files
        jobs[job_id]["message"] = "Saving separated audio stems..."
        jobs[job_id]["progress"] = 96

        job_dir = os.path.dirname(input_path)
        for i, stem_name in enumerate(model.sources):
            stem_file_path = os.path.join(job_dir, f"{stem_name}.wav")
            # Save at 44.1 kHz, matching the resampling step
            torchaudio.save(stem_file_path, sources[i].cpu(), 44100)
            print(f"[{job_id}] Saved stem: {stem_file_path}")

        # 6. Complete job
        jobs[job_id]["status"] = "done"
        jobs[job_id]["progress"] = 100
        jobs[job_id]["message"] = "Stem separation completed successfully!"
        jobs[job_id]["stems"] = model.sources
        print(f"[{job_id}] Separation completed successfully.")

    except Exception as e:
        error_msg = str(e)
        print(f"[{job_id}] Separation worker error: {error_msg}")
        jobs[job_id]["status"] = "error"
        jobs[job_id]["progress"] = 100
        jobs[job_id]["message"] = f"Separation error: {error_msg}"


# -------------------------------------------------------------------------
# API Endpoints
# -------------------------------------------------------------------------
@app.post("/separate")
async def separate(
    file: UploadFile = File(...),
    model: str = Form("htdemucs"),
    stems: List[str] = Form(...)
):
    try:
        # Normalize stems parameter if it contains comma-separated values or JSON strings
        parsed_stems = []
        for s in stems:
            if "," in s:
                parsed_stems.extend([x.strip() for x in s.split(",")])
            else:
                parsed_stems.append(s.strip())

        # Generate job id
        job_id = str(uuid.uuid4())
        job_dir = os.path.join(JOBS_BASE_DIR, job_id)
        os.makedirs(job_dir, exist_ok=True)

        # Retrieve extension
        _, ext = os.path.splitext(file.filename)
        if not ext:
            ext = ".mp3" # Fallback default
        input_path = os.path.join(job_dir, f"input{ext}")

        # Save uploaded file to input path
        with open(input_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Initialize job record
        jobs[job_id] = {
            "status": "queued",
            "progress": 0,
            "message": "Initializing job...",
            "stems": []
        }

        # Spawn background thread to perform Demucs separation
        thread = threading.Thread(
            target=run_separation_task,
            args=(job_id, input_path, model, parsed_stems),
            daemon=True
        )
        thread.start()

        return {"job_id": job_id}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to initiate separation: {str(e)}")


@app.get("/status/{job_id}")
def get_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job ID not found")
    return jobs[job_id]


@app.get("/download/{job_id}/{stem}")
def download_stem(job_id: str, stem: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job ID not found")
    
    # Normalize stem names (e.g. check vocals, drums, bass, other, guitar, piano)
    stem = stem.lower().strip()
    
    # Find WAV file
    stem_file_path = os.path.join(JOBS_BASE_DIR, job_id, f"{stem}.wav")
    if not os.path.exists(stem_file_path):
        raise HTTPException(status_code=404, detail=f"Stem '{stem}' not found for this job. Make sure the separation model supports it.")
    
    # Stream WAV audio file
    return FileResponse(
        path=stem_file_path,
        media_type="audio/wav",
        filename=f"{stem}.wav"
    )


@app.delete("/job/{job_id}")
def delete_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job ID not found")
    
    # Clean up temp folder
    job_dir = os.path.join(JOBS_BASE_DIR, job_id)
    if os.path.exists(job_dir):
        try:
            shutil.rmtree(job_dir)
            print(f"[{job_id}] Cleaned up files.")
        except Exception as e:
            print(f"[{job_id}] Failed to clean up: {e}")

    # Remove from active jobs dictionary
    jobs.pop(job_id, None)
    return {"status": "success", "message": f"Job {job_id} cleaned up successfully."}


# -------------------------------------------------------------------------
# YouTube / SoundCloud URL Download Endpoints
# -------------------------------------------------------------------------
class DownloadUrlRequest(BaseModel):
    url: str

def validate_platform_url(url: str) -> bool:
    YT_PATTERN = r'(youtube\.com/(watch\?v=|shorts/)|youtu\.be/)[\w-]+'
    SC_PATTERN = r'soundcloud\.com/[\w-]+/[\w-]+'
    return bool(re.search(YT_PATTERN, url, re.IGNORECASE)) or bool(re.search(SC_PATTERN, url, re.IGNORECASE))

def sanitize_filename(name: str) -> str:
    # Keep alphanumeric, spaces, hyphens, underscores
    sanitized = re.sub(r'[^\w\s-]', '', name).strip()
    # Replace multiple spaces/hyphens with a single underscore
    sanitized = re.sub(r'[-\s]+', '_', sanitized)
    return sanitized or "track"

def clean_ansi(text: str) -> str:
    ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
    return ansi_escape.sub('', text)

def download_timeout_watchdog(job_id: str):
    if job_id in download_jobs:
        job = download_jobs[job_id]
        if job["status"] not in ["done", "error"]:
            print(f"[{job_id}] Download timed out after 120s")
            job["status"] = "error"
            job["error"] = "Download timed out after 120s"
            # Clean up files on timeout
            downloads_dir = os.path.join(DOWNLOADS_BASE_DIR, job_id)
            if os.path.exists(downloads_dir):
                shutil.rmtree(downloads_dir, ignore_errors=True)

def preflight_check(url: str) -> dict:
    """
    Lightweight info fetch to verify if the video is live, private, or deleted.
    Bypasses other transient errors.
    """
    ydl_opts = {
        'quiet': True,
        'no_warnings': True,
        'skip_download': True,
        'extract_flat': True,
        'socket_timeout': 10,
        'nocheckcertificate': True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            
            is_live = info.get('is_live', False)
            if is_live:
                return {
                    'ok': False,
                    'error_reason': 'live_stream',
                    'title': info.get('title'),
                    'uploader': info.get('uploader') or info.get('channel') or info.get('creator'),
                    'raw_error': 'Video is a live stream'
                }
            
            return {
                'ok': True,
                'title': info.get('title'),
                'duration': info.get('duration'),
                'uploader': info.get('uploader') or info.get('channel') or info.get('creator'),
                'channel': info.get('channel'),
                'is_live': False,
            }
    except yt_dlp.utils.DownloadError as e:
        err = str(e).lower()
        if 'private' in err:
            return { 'ok': False, 'error_reason': 'private', 'raw_error': str(e) }
        if 'video unavailable' in err and ('removed' in err or 'not exist' in err or 'does not exist' in err or '404' in err):
            return { 'ok': False, 'error_reason': 'deleted', 'raw_error': str(e) }
        return { 'ok': True }
    except Exception:
        return { 'ok': True }

def make_progress_hook(job_id: str):
    def hook(d):
        job = download_jobs[job_id]
        
        # If watchdog marked as error, abort
        if job.get('status') == 'error':
            raise Exception("Task aborted")
            
        if d['status'] == 'downloading':
            downloaded = d.get('downloaded_bytes', 0)
            if downloaded == 0:
                job['message'] = 'Connecting to server...'
                return
                
            # First real bytes: transition from processing → downloading
            job['status'] = 'downloading'
            total      = d.get('total_bytes') or d.get('total_bytes_estimate', 0)
            speed      = d.get('speed', 0) or 0       # bytes/sec
            eta        = d.get('eta', 0) or 0          # seconds
            
            def fmt_bytes(b):
                if b < 1024: return f"{b}B"
                if b < 1024**2: return f"{b/1024:.1f}KB"
                return f"{b/1024**2:.1f}MB"
                
            pct = (downloaded / total * 100) if total > 0 else 0
            
            # Map 0–100% download → 0–80% overall progress
            job['progress']         = max(1.0, round(pct * 0.8, 1))
            job['downloaded_bytes'] = downloaded
            job['total_bytes']      = total
            job['speed_bps']        = speed
            job['eta_seconds']      = eta
            job['downloaded_str']   = fmt_bytes(downloaded)
            job['total_str']        = fmt_bytes(total) if total > 0 else '???'
            job['speed_str']        = f"{fmt_bytes(speed)}/s" if speed > 0 else '...'
            job['eta_str']          = f"{eta}s" if eta > 0 else '...'
            job['message']          = f"{fmt_bytes(downloaded)} of {fmt_bytes(total) if total else '???'}"
                
        elif d['status'] == 'finished':
            job['progress'] = 85.0
            job['status']   = 'converting'
            job['message']  = 'Converting to WAV with ffmpeg...'
            
    return hook

def run_download_task(job_id: str, url: str):
    # Setup timer watchdog for 120 seconds
    timer = threading.Timer(120.0, download_timeout_watchdog, args=(job_id,))
    timer.start()
    
    try:
        downloads_dir = os.path.join(DOWNLOADS_BASE_DIR, job_id)
        os.makedirs(downloads_dir, exist_ok=True)
        
        progress_hook = make_progress_hook(job_id)
        
        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': f'{downloads_dir}/audio.%(ext)s',
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'wav',
            }],
            'extractor_args': {
                'youtube': {
                    'player_client': ['ios', 'android']
                }
            },
            'progress_hooks': [progress_hook],
            'quiet': True,
            'nocheckcertificate': True,
            'ignoreerrors': False,
            'no_warnings': True,
            'prefer_ffmpeg': True,
            'socket_timeout': 30,
            'retries': 3,
            'fragment_retries': 3,
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            title = info.get("title", "Unknown Title")
            artist = info.get("artist") or info.get("uploader") or info.get("creator") or "Unknown Artist"
            duration_sec = int(info.get("duration", 0))
            
            # Get thumbnail
            thumbnail = ""
            thumbnails = info.get("thumbnails", [])
            if thumbnails:
                thumbnail = thumbnails[-1].get("url") or ""
            else:
                thumbnail = info.get("thumbnail") or ""
                
            file_path = os.path.join(downloads_dir, "audio.wav")
            if not os.path.exists(file_path):
                # find any .wav file in the download directory
                for f in os.listdir(downloads_dir):
                    if f.endswith(".wav"):
                        file_path = os.path.join(downloads_dir, f)
                        break
            
            # Save results to both url_jobs (for stream endpoint) and download_jobs
            result = {
                "job_id": job_id,
                "title": title,
                "artist": artist,
                "duration_sec": duration_sec,
                "thumbnail": thumbnail,
                "file_path": file_path
            }
            url_jobs[job_id] = result
            
            # Cancel timer
            timer.cancel()
            
            # Check if watchdog already timed out
            if download_jobs[job_id]['status'] != 'error':
                download_jobs[job_id]['status'] = 'done'
                download_jobs[job_id]['progress'] = 100.0
                download_jobs[job_id]['message'] = 'Download and conversion complete.'
                download_jobs[job_id]['file_path'] = file_path
                download_jobs[job_id]['track_info'] = {
                    "title": title,
                    "artist": artist,
                    "uploader": artist,
                    "duration": duration_sec,
                    "duration_sec": duration_sec,
                    "thumbnail": thumbnail
                }
                
    except yt_dlp.utils.DownloadError as e:
        timer.cancel()
        shutil.rmtree(os.path.join(DOWNLOADS_BASE_DIR, job_id), ignore_errors=True)
        print(f"Download failed: {e}")
        if download_jobs[job_id]['status'] != 'error':
            download_jobs[job_id]['status'] = 'error'
            download_jobs[job_id]['error'] = str(e)
            download_jobs[job_id]['message'] = 'Download error.'
            
    except Exception as e:
        timer.cancel()
        shutil.rmtree(os.path.join(DOWNLOADS_BASE_DIR, job_id), ignore_errors=True)
        print(f"Download exception: {e}")
        if download_jobs[job_id]['status'] != 'error':
            download_jobs[job_id]['status'] = 'error'
            download_jobs[job_id]['error'] = f"{type(e).__name__}: {str(e)}"
            download_jobs[job_id]['message'] = 'An unexpected error occurred.'

USER_MESSAGES = {
    "drm": "This video is protected by DRM (Digital Rights Management). Record labels like Universal, Sony, and Warner block audio extraction on official VEVO videos.",
    "private": "This video is private. Only the owner can access it.",
    "geo_blocked": "This video is not available in your region (Mexico).",
    "age_restricted": "This video requires a YouTube account to verify age.",
    "deleted": "This video has been removed from YouTube.",
    "live_stream": "Live streams cannot be downloaded.",
    "no_audio_formats": "No downloadable audio format was found for this video.",
    "copyright": "This video is blocked due to copyright restrictions.",
    "unknown": "yt-dlp could not process this URL."
}

@app.post("/download-url")
def download_url(req: DownloadUrlRequest):
    url = req.url.strip()
    
    # Validate platform
    if not validate_platform_url(url):
        return JSONResponse(
            status_code=400,
            content={
                "error_reason": "invalid_url",
                "user_message": "Only YouTube and SoundCloud URLs are supported."
            }
        )
        
    # Run info-extraction preflight check
    preflight = preflight_check(url)
    if not preflight["ok"]:
        reason = preflight.get("error_reason") or "unknown"
        user_msg = USER_MESSAGES.get(reason) or USER_MESSAGES["unknown"]
        
        return JSONResponse(
            status_code=422,
            content={
                "error_reason": reason,
                "title": preflight.get("title"),
                "uploader": preflight.get("uploader"),
                "raw_error": preflight.get("raw_error") or f"Preflight check failed: {reason}",
                "user_message": user_msg
            }
        )
        
    job_id = str(uuid.uuid4())
    
    # Initialize download job state in 'processing' mode
    download_jobs[job_id] = {
        "status": "processing",
        "progress": 0.0,
        "message": "Resolving audio stream...",
        "error": None,
        "file_path": None,
        "track_info": None,
        "downloaded_str": "...",
        "total_str": "...",
        "speed_str": "...",
        "eta_str": "..."
    }
    
    # Spawn background thread to perform yt-dlp download
    thread = threading.Thread(
        target=run_download_task,
        args=(job_id, url),
        daemon=True
    )
    thread.start()
    
    return {"job_id": job_id}

@app.get("/download-status/{job_id}")
def get_download_status(job_id: str):
    if job_id not in download_jobs:
        raise HTTPException(status_code=404, detail="Download job ID not found")
    job = download_jobs[job_id]
    return {
        "status": job.get("status"),
        "progress": job.get("progress"),
        "message": job.get("message"),
        "downloaded_str": job.get("downloaded_str", "..."),
        "total_str": job.get("total_str", "..."),
        "speed_str": job.get("speed_str", "..."),
        "eta_str": job.get("eta_str", "..."),
        "track_info": job.get("track_info")
    }

@app.get("/health")
def health_check():
    return {"status": "ok", "version": "1.0"}

@app.get("/audio/{job_id}")
def stream_audio(job_id: str):
    if job_id not in url_jobs:
        raise HTTPException(status_code=404, detail="Job ID not found")
        
    job_info = url_jobs[job_id]
    title = job_info["title"]
    file_path = job_info["file_path"]
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Audio file not found on disk")
        
    filename = f"{sanitize_filename(title)}.wav"
    
    return FileResponse(
        path=file_path,
        media_type="audio/wav",
        filename=filename,
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )

@app.delete("/audio/{job_id}")
def delete_audio(job_id: str):
    # Clean up from url_jobs and download_jobs
    url_jobs.pop(job_id, None)
    download_jobs.pop(job_id, None)
    
    # Clean up folder
    downloads_dir = os.path.join(DOWNLOADS_BASE_DIR, job_id)
    if os.path.exists(downloads_dir):
        try:
            shutil.rmtree(downloads_dir)
        except Exception as e:
            print(f"Failed to clean up downloads folder for {job_id}: {e}")
            
    return {"status": "success", "message": f"URL job {job_id} cleaned up successfully."}

@app.delete("/download-job/{job_id}")
def cancel_download_job(job_id: str):
    if job_id not in download_jobs:
        raise HTTPException(status_code=404, detail="Job ID not found")
        
    # Mark status as error so the progress hook aborts the active download
    job = download_jobs[job_id]
    job["status"] = "error"
    job["error"] = "Cancelled by user"
    job["message"] = "Download cancelled by user."
    
    # Clean up folder
    downloads_dir = os.path.join(DOWNLOADS_BASE_DIR, job_id)
    if os.path.exists(downloads_dir):
        try:
            shutil.rmtree(downloads_dir)
        except Exception as e:
            print(f"Failed to clean up download folder on cancellation for {job_id}: {e}")
            
    url_jobs.pop(job_id, None)
    download_jobs.pop(job_id, None)
    return {"status": "success", "message": f"Download job {job_id} cancelled."}


@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    # Helper endpoint: serves the index.html frontend file from the root if present
    frontend_path = os.path.join(os.path.dirname(__file__), "index.html")
    if os.path.exists(frontend_path):
        with open(frontend_path, "r", encoding="utf-8") as f:
            return f.read()
    return """
    <html>
        <head><title>Stem Splitter API</title></head>
        <body style="background-color:#0A0A0F; color:#FFFFFF; font-family:sans-serif; text-align:center; padding-top:100px;">
            <h1>🎙️ Stem Splitter API is running!</h1>
            <p>Please serve the frontend or make sure index.html is placed in this directory.</p>
        </body>
    </html>
    """
