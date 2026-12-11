from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.assessor import run_assessment_agent
from app.engine import evaluate_evidence
from app.models import EvidencePayload
from app.skill_loader import load_skill

load_dotenv()

app = FastAPI(title="Squat Coach AI (Vercel Serverless)", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AssessRequest(BaseModel):
    evidence: EvidencePayload
    vision_llm_usage: dict[str, Any] = {"used": False}


class LocateBarRequest(BaseModel):
    image_b64: str
    shoulder_xy_norm: tuple[float, float] | None = None


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "runtime": "vercel"}


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    return {
        "server_cv": False,
        "execution_mode": "vercel_browser_cv",
        "supported_formats": [".mp4", ".mov", ".webm", ".mkv", ".avi"],
        "browser_playback_recommended": [".mp4", ".webm"],
        "max_upload_mb": 100,
        "max_duration_s": 90.0,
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


@app.post("/api/locate-bar")
def locate_bar_vision(req: LocateBarRequest) -> dict[str, Any]:
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        return {"found": False, "usage": {"used": False, "reason": "ANTHROPIC_API_KEY not set"}}
    try:
        import anthropic

        model = os.getenv("ANTHROPIC_VISION_MODEL", os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"))
        hint = ""
        if req.shoulder_xy_norm is not None:
            hint = f" Hint: visible shoulder landmark is near (x={req.shoulder_xy_norm[0]:.3f}, y={req.shoulder_xy_norm[1]:.3f})."
        prompt = (
            "Locate the center of the barbell end/plate sleeve resting on the lifter's upper back in this side-view frame. "
            "If plates are visible, return the center of the circular plate/sleeve. "
            "If no barbell is clearly visible, set bar_found=false.\n"
            f"{hint}\n"
            'Return ONLY valid JSON: {"bar_found": bool, "x_norm": float, "y_norm": float, "box_size_norm": float, "reason": str}.'
        )
        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(
            model=model,
            max_tokens=220,
            temperature=0.0,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": req.image_b64}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        raw_text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()
        if "```" in raw_text:
            raw_text = raw_text.split("```")[1]
            if raw_text.lstrip().startswith("json"):
                raw_text = raw_text.lstrip()[4:]
        parsed = json.loads(raw_text.strip())
        usage = {
            "used": True,
            "model": model,
            "input_tokens": getattr(resp.usage, "input_tokens", 0),
            "output_tokens": getattr(resp.usage, "output_tokens", 0),
        }
        if not parsed.get("bar_found"):
            return {"found": False, "usage": usage}
        return {
            "found": True,
            "x_norm": float(parsed["x_norm"]),
            "y_norm": float(parsed["y_norm"]),
            "box_size_norm": max(0.05, min(0.18, float(parsed.get("box_size_norm", 0.08)))),
            "usage": usage,
        }
    except Exception as exc:
        return {"found": False, "usage": {"used": True, "error": str(exc)}}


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
