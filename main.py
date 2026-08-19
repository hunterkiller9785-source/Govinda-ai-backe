import os
from pathlib import Path
from typing import Optional

import replicate
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

app = FastAPI(title="Govinda AI API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = "prunaai/p-video"
jobs = {}

@app.get("/")
def home():
    return {"ok": True, "app": "Govinda AI", "ai": "Replicate / prunaai/p-video"}

@app.get("/api/health")
def health():
    return {"status": "healthy", "replicate_configured": bool(os.getenv("REPLICATE_API_TOKEN"))}

@app.post("/api/generate-video")
async def generate_video(
    prompt: str = Form(...),
    ratio: str = Form("9:16"),
    duration: int = Form(15),
    language: str = Form("English"),
    image: Optional[UploadFile] = File(None),
):
    if not os.getenv("REPLICATE_API_TOKEN"):
        raise HTTPException(500, "REPLICATE_API_TOKEN is not configured on the server.")
    if not prompt.strip():
        raise HTTPException(400, "Prompt is required.")
    if ratio not in {"9:16", "16:9", "1:1"}:
        raise HTTPException(400, "Invalid ratio.")
    if duration < 1 or duration > 20:
        raise HTTPException(400, "Duration must be 1-20 seconds.")

    if not image:
        raise HTTPException(400, "Please upload a product image.")

    content_type = image.content_type or ""
    if content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(400, "Only JPG, PNG and WEBP images are supported.")

    # Replicate's Python client handles local file inputs for models that accept files.
    # The API token stays on the server and is never sent to the Android app.
    try:
        prediction = replicate.predictions.create(
            model=MODEL,
            input={
                "image": image.file,
                "prompt": prompt,
                "duration": duration,
                "resolution": "720p",
                "save_audio": True,
                "aspect_ratio": ratio,
                "prompt_upsampling": True,
            },
        )
    except Exception as exc:
        raise HTTPException(502, f"AI video provider error: {exc}")

    jobs[prediction.id] = {
        "id": prediction.id,
        "status": prediction.status,
        "progress": 5,
        "prompt": prompt,
        "ratio": ratio,
        "duration": duration,
        "language": language,
        "video_url": None,
    }
    return jobs[prediction.id]

@app.get("/api/video-status/{job_id}")
def video_status(job_id: str):
    try:
        prediction = replicate.predictions.get(job_id)
    except Exception as exc:
        raise HTTPException(502, f"Could not read AI job: {exc}")

    status = prediction.status
    if status == "starting":
        progress = 10
    elif status == "processing":
        progress = 60
    elif status == "succeeded":
        progress = 100
    else:
        progress = 100 if status in {"failed", "canceled"} else 10

    video_url = None
    if status == "succeeded" and prediction.output:
        output = prediction.output
        if isinstance(output, (list, tuple)):
            output = output[0] if output else None
        if output is not None:
            video_url = getattr(output, "url", None)
            if callable(video_url):
                video_url = video_url()

    result = jobs.get(job_id, {"id": job_id})
    result.update({
        "status": status,
        "progress": progress,
        "video_url": video_url,
        "error": prediction.error,
    })
    jobs[job_id] = result
    return result

@app.get("/api/my-videos")
def my_videos():
    return list(jobs.values())
