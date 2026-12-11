from __future__ import annotations

import json
import os
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.assessor import run_assessment_agent
from app.engine import evaluate_evidence
from app.models import AssessmentReport, EvidencePayload
from app.skill_loader import load_skill
from app.vision import extract_video_evidence

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = BASE_DIR / "runs"
STATIC_DIR = BASE_DIR / "static"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
MAX_UPLOAD_MB = 100
MAX_DURATION_S = 90.0

app = FastAPI(title="Squat Coach AI", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS_LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}


class RetrackBarRequest(BaseModel):
    x_norm: float
    y_norm: float
    frame: int = 0


class AssessRequest(BaseModel):
    evidence: EvidencePayload
    vision_llm_usage: dict[str, Any] = {"used": False}


def _update_job(job_id: str, **updates: Any) -> None:
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(updates)


def _run_pipeline(
    job_id: str,
    video_path: Path,
    manual_bar_tap: dict[str, float] | None = None,
) -> None:
    job_dir = video_path.parent
    try:
        _update_job(job_id, status="processing", progress=5, stage="Loading assessment skill...")
        skill = load_skill()

        def _prog(pct: int, msg: str) -> None:
            _update_job(job_id, progress=pct, stage=msg)

        evidence, vision_llm_usage = extract_video_evidence(
            video_path=video_path,
            manual_bar_tap=manual_bar_tap,
            max_process_fps=15.0,
            max_duration_s=MAX_DURATION_S,
            progress_cb=_prog,
        )
        (job_dir / "evidence.json").write_text(evidence.model_dump_json(indent=2), encoding="utf-8")

        _update_job(job_id, progress=90, stage="Evaluating criteria from skill/criteria.yaml...")
        pre_evals, non_assessable = evaluate_evidence(evidence, skill)

        _update_job(job_id, progress=95, stage="Generating grounded feedback...")
        report = run_assessment_agent(
            evidence=evidence,
            skill=skill,
            pre_evals=pre_evals,
            non_assessable=non_assessable,
            vision_llm_usage=vision_llm_usage,
        )
        (job_dir / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

        _update_job(
            job_id,
            status="completed",
            progress=100,
            stage="Analysis complete.",
            evidence=evidence.model_dump(),
            report=report.model_dump(),
            error=None,
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            progress=100,
            stage="Analysis failed.",
            error=str(exc),
        )


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok"}


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    return {
        "server_cv": True,
        "execution_mode": "local_python_cv",
        "supported_formats": sorted(ALLOWED_EXTENSIONS),
        "browser_playback_recommended": [".mp4", ".webm"],
        "max_upload_mb": MAX_UPLOAD_MB,
        "max_duration_s": MAX_DURATION_S,
        "anthropic_api_configured": bool(os.getenv("ANTHROPIC_API_KEY", "").strip()),
        "recording_requirements": [
            "Side-view camera angle (~90 deg profile to the lifter, showing full body from head to feet).",
            "Keep the lifter and barbell plates inside the frame throughout the entire repetition.",
            "Steady camera (tripod/stationary) with clear lighting and minimal occlusion from rack uprights.",
            "Perform 1 to 10 repetitions within 90 seconds.",
        ],
    }


@app.get("/api/skill")
def get_skill() -> dict[str, Any]:
    return load_skill()


@app.post("/api/assess")
def assess_evidence(req: AssessRequest) -> dict[str, Any]:
    skill = load_skill()
    pre_evals, non_assessable = evaluate_evidence(req.evidence, skill)
    report = run_assessment_agent(
        evidence=req.evidence,
        skill=skill,
        pre_evals=pre_evals,
        non_assessable=non_assessable,
        vision_llm_usage=req.vision_llm_usage,
    )
    return {
        "evidence": req.evidence.model_dump(),
        "report": report.model_dump(),
    }


@app.post("/api/analyze")
async def analyze_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    manual_bar_x: float | None = Form(default=None),
    manual_bar_y: float | None = Form(default=None),
    manual_bar_frame: int | None = Form(default=None),
) -> dict[str, str]:
    filename = file.filename or "upload.mp4"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Supported formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    job_id = uuid.uuid4().hex[:12]
    job_dir = RUNS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    video_path = job_dir / f"input{ext}"

    total_bytes = 0
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    try:
        with video_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    out.close()
                    shutil.rmtree(job_dir, ignore_errors=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum size of {MAX_UPLOAD_MB} MB.",
                    )
                out.write(chunk)
    except HTTPException:
        raise
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}")

    if total_bytes < 1024:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty or too small to be a valid video.")

    tap = None
    if manual_bar_x is not None and manual_bar_y is not None:
        tap = {
            "x_norm": float(manual_bar_x),
            "y_norm": float(manual_bar_y),
            "frame": int(manual_bar_frame or 0),
        }

    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "filename": filename,
            "video_path": str(video_path),
            "status": "queued",
            "progress": 2,
            "stage": "Upload received. Queued for analysis...",
            "error": None,
            "evidence": None,
            "report": None,
        }

    background_tasks.add_task(_run_pipeline, job_id, video_path, tap)
    return {"job_id": job_id}


def _load_job_or_404(job_id: str) -> dict[str, Any]:
    with JOBS_LOCK:
        if job_id in JOBS:
            return dict(JOBS[job_id])

    # Try recovering persisted job from disk
    job_dir = RUNS_DIR / job_id
    if not job_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found.")
    ev_path = job_dir / "evidence.json"
    rp_path = job_dir / "report.json"
    vids = list(job_dir.glob("input.*"))
    if not vids:
        raise HTTPException(status_code=404, detail="Job video not found.")
    job = {
        "job_id": job_id,
        "filename": vids[0].name,
        "video_path": str(vids[0]),
        "status": "completed" if (ev_path.exists() and rp_path.exists()) else "failed",
        "progress": 100,
        "stage": "Loaded from disk.",
        "error": None if (ev_path.exists() and rp_path.exists()) else "Incomplete run on disk.",
        "evidence": json.loads(ev_path.read_text(encoding="utf-8")) if ev_path.exists() else None,
        "report": json.loads(rp_path.read_text(encoding="utf-8")) if rp_path.exists() else None,
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
    return dict(job)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = _load_job_or_404(job_id)
    return {
        "job_id": job["job_id"],
        "filename": job["filename"],
        "status": job["status"],
        "progress": job["progress"],
        "stage": job["stage"],
        "error": job["error"],
        "evidence": job["evidence"],
        "report": job["report"],
    }


@app.post("/api/jobs/{job_id}/retrack-bar")
def retrack_bar(job_id: str, req: RetrackBarRequest, background_tasks: BackgroundTasks) -> dict[str, str]:
    job = _load_job_or_404(job_id)
    video_path = Path(job["video_path"])
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Original video missing.")

    tap = {
        "x_norm": max(0.01, min(0.99, req.x_norm)),
        "y_norm": max(0.01, min(0.99, req.y_norm)),
        "frame": max(0, req.frame),
    }
    _update_job(job_id, status="queued", progress=5, stage="Re-tracking barbell from manual tap...", error=None)
    background_tasks.add_task(_run_pipeline, job_id, video_path, tap)
    return {"job_id": job_id}


@app.post("/api/jobs/{job_id}/reassess")
def reassess_with_current_skill(job_id: str) -> dict[str, Any]:
    """Re-evaluate existing evidence against current skill/criteria.yaml without re-running CV."""
    job = _load_job_or_404(job_id)
    if not job.get("evidence"):
        raise HTTPException(status_code=400, detail="No extracted evidence available for this job.")

    skill = load_skill()
    evidence = EvidencePayload.model_validate(job["evidence"])
    pre_evals, non_assessable = evaluate_evidence(evidence, skill)
    report = run_assessment_agent(
        evidence=evidence,
        skill=skill,
        pre_evals=pre_evals,
        non_assessable=non_assessable,
        vision_llm_usage={"used": False},
    )
    job_dir = Path(job["video_path"]).parent
    (job_dir / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    _update_job(job_id, report=report.model_dump())
    return {
        "job_id": job_id,
        "evidence": job["evidence"],
        "report": report.model_dump(),
    }


@app.get("/api/jobs/{job_id}/video")
def get_job_video(job_id: str) -> FileResponse:
    job = _load_job_or_404(job_id)
    video_path = Path(job["video_path"])
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video file not found.")
    return FileResponse(path=video_path, filename=job["filename"])


@app.get("/")
def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not built yet.")
    return FileResponse(index_path)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
