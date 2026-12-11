from __future__ import annotations

import copy
from pathlib import Path

from fastapi.testclient import TestClient

from app.assessor import validate_agent_output
from app.engine import evaluate_evidence
from app.main import app
from app.models import EvidencePayload
from app.skill_loader import load_skill
from app.vision import extract_video_evidence


def test_validator_rejects_bad_outputs() -> None:
    """Phase 4 exit check: validator rejects unknown criterion_id, invented numbers, and dishonest kind/origin."""
    skill = load_skill()
    # Minimal synthetic evidence with 1 rep
    evidence = EvidencePayload.model_validate(
        {
            "video": {
                "filename": "dummy.mp4",
                "width": 720,
                "height": 1280,
                "fps": 30.0,
                "duration_s": 5.0,
                "frames": 150,
                "processed_frames": 75,
                "frame_stride": 2,
            },
            "quality": {
                "side_view_confidence": 0.94,
                "facing_direction": "right",
                "mean_landmark_visibility": 0.90,
                "bar_track_coverage": 0.95,
                "bar_init_method": "plate_heuristic",
                "warnings": [],
            },
            "reps": [
                {
                    "rep": 1,
                    "start_frame": 10,
                    "bottom_frame": 60,
                    "end_frame": 110,
                    "start_s": 0.33,
                    "bottom_s": 2.0,
                    "end_s": 3.67,
                    "min_landmark_visibility": 0.85,
                    "mean_landmark_visibility": 0.90,
                    "bar_track_coverage": 0.95,
                    "metrics": {
                        "hip_below_knee_norm": {
                            "value": 0.12,
                            "unit": "torso_lengths",
                            "kind": "estimate",
                            "confidence": 0.9,
                        },
                        "back_angle_bottom_deg": {
                            "value": 45.0,
                            "unit": "degrees",
                            "kind": "estimate",
                            "confidence": 0.9,
                        },
                    },
                }
            ],
            "frames": [],
        }
    )
    pre_evals, _ = evaluate_evidence(evidence, skill)

    bad_payload = {
        "summary": {
            "consistent_across_reps": "1 rep.",
            "top_issues": ["None"],
            "cannot_assess_overview": "None",
        },
        "findings": [
            {
                "rep": 1,
                "criterion_id": "INVENTED-RULE",
                "source": "Fake section",
                "result": "meets_standard",
                "evidence": {
                    "frame": 60,
                    "timestamp_s": 2.0,
                    "measurement": "999.9 degrees",
                    "kind": "observed",
                },
                "explanation": "Fake.",
                "feedback": "Fake.",
                "uncertainty": "None",
                "threshold_origin": "document",
            },
            {
                "rep": 1,
                "criterion_id": "BACK-ANGLE-BOTTOM",
                "source": "Loaded Human Movement; Learning to Squat - Generating hip drive; Fig. 2-5",
                "result": "meets_standard",
                "evidence": {
                    "frame": 60,
                    "timestamp_s": 2.0,
                    "measurement": "77.7 degrees",  # invented number!
                    "kind": "observed",  # dishonest kind!
                },
                "explanation": "Looks good.",
                "feedback": "Keep doing it.",
                "uncertainty": "Low",
                "threshold_origin": "document",  # dishonest origin!
            },
        ],
    }

    errors = validate_agent_output(bad_payload, skill, evidence, pre_evals)
    assert any("INVENTED-RULE" in e for e in errors)
    assert any("77.7" in e for e in errors)
    assert any("evidence.kind='observed'" in e for e in errors)
    assert any("threshold_origin='document'" in e for e in errors)


def test_yaml_threshold_change_flips_verdict() -> None:
    """Phase 3 exit check: modifying a threshold in skill dict flips verdict without code edits."""
    skill = load_skill()
    evidence = EvidencePayload.model_validate(
        {
            "video": {
                "filename": "dummy.mp4",
                "width": 720,
                "height": 1280,
                "fps": 30.0,
                "duration_s": 5.0,
                "frames": 150,
                "processed_frames": 75,
                "frame_stride": 2,
            },
            "quality": {
                "side_view_confidence": 0.94,
                "facing_direction": "right",
                "mean_landmark_visibility": 0.90,
                "bar_track_coverage": 0.95,
                "bar_init_method": "plate_heuristic",
                "warnings": [],
            },
            "reps": [
                {
                    "rep": 1,
                    "start_frame": 10,
                    "bottom_frame": 60,
                    "end_frame": 110,
                    "start_s": 0.33,
                    "bottom_s": 2.0,
                    "end_s": 3.67,
                    "min_landmark_visibility": 0.85,
                    "mean_landmark_visibility": 0.90,
                    "bar_track_coverage": 0.95,
                    "metrics": {
                        "hip_below_knee_norm": {
                            "value": 0.10,
                            "unit": "torso_lengths",
                            "kind": "estimate",
                            "confidence": 0.9,
                        }
                    },
                }
            ],
            "frames": [],
        }
    )
    pre1, _ = evaluate_evidence(evidence, skill)
    depth1 = [p for p in pre1 if p.criterion_id == "DEPTH"][0]
    assert depth1.result == "meets_standard"

    modified = copy.deepcopy(skill)
    for c in modified["assessable_criteria"]:
        if c["id"] == "DEPTH":
            c["app_parameters"]["threshold"] = 0.20
    pre2, _ = evaluate_evidence(evidence, modified)
    depth2 = [p for p in pre2 if p.criterion_id == "DEPTH"][0]
    assert depth2.result == "does_not_meet_standard"


def test_api_upload_and_poll_common_sample() -> None:
    """End-to-end check on common sample if present."""
    sample = Path("samples/common_sample.mp4")
    if not sample.exists():
        return
    client = TestClient(app)
    with sample.open("rb") as f:
        resp = client.post("/api/analyze", files={"file": ("common_sample.mp4", f, "video/mp4")})
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["status"] == "completed", f"Job error: {job.get('error')}"
    assert job["evidence"]["quality"]["side_view_confidence"] >= 0.80
    assert len(job["evidence"]["reps"]) == 2
    assert len(job["report"]["findings"]) == 24


def test_hard_non_side_and_occluded_clips() -> None:
    """Verify oblique/non-side and severely occluded clips trigger cannot_assess."""
    skill = load_skill()
    oblique = Path("samples/hard_front_view.mp4")
    if oblique.exists():
        ev, _ = extract_video_evidence(oblique)
        assert ev.quality.side_view_confidence < 0.65
        assert any("side-on" in w for w in ev.quality.warnings)
        pre, _ = evaluate_evidence(ev, skill)
        for p in pre:
            if p.criterion_id in ("DEPTH", "BACK-ANGLE-BOTTOM", "BAR-MIDFOOT"):
                assert p.result == "cannot_assess"

    occluded = Path("samples/hard_occluded.mp4")
    if occluded.exists():
        ev, _ = extract_video_evidence(occluded)
        pre, _ = evaluate_evidence(ev, skill)
        assert all(p.result == "cannot_assess" for p in pre)


def test_vercel_serverless_api_assess() -> None:
    """Verify lightweight api/index.py entrypoint works without OpenCV/MediaPipe."""
    from api.index import app as vercel_app

    client = TestClient(vercel_app)
    cfg = client.get("/api/config")
    assert cfg.status_code == 200
    assert cfg.json()["server_cv"] is False

    skill_res = client.get("/api/skill")
    assert skill_res.status_code == 200
    assert len(skill_res.json()["criteria"]) == 16

    payload = {
        "evidence": {
            "video": {
                "filename": "clip.mp4",
                "width": 360,
                "height": 640,
                "fps": 30.0,
                "duration_s": 5.0,
                "frames": 150,
                "processed_frames": 60,
                "frame_stride": 2,
            },
            "quality": {
                "side_view_confidence": 0.94,
                "facing_direction": "left",
                "mean_landmark_visibility": 0.92,
                "bar_track_coverage": 0.95,
                "bar_init_method": "plate_heuristic",
                "warnings": [],
            },
            "reps": [
                {
                    "rep": 1,
                    "start_frame": 10,
                    "bottom_frame": 50,
                    "end_frame": 90,
                    "start_s": 0.33,
                    "bottom_s": 1.67,
                    "end_s": 3.0,
                    "min_landmark_visibility": 0.88,
                    "mean_landmark_visibility": 0.92,
                    "bar_track_coverage": 0.95,
                    "metrics": {
                        "hip_below_knee_norm": {"value": 0.08, "unit": "torso_lengths", "kind": "estimate", "confidence": 0.9},
                        "back_angle_bottom_deg": {"value": 46.0, "unit": "degrees", "kind": "estimate", "confidence": 0.9},
                    },
                }
            ],
            "frames": [],
        }
    }
    res = client.post("/api/assess", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert len(body["report"]["findings"]) == 12
    assert any(f["criterion_id"] == "DEPTH" and f["result"] == "meets_standard" for f in body["report"]["findings"])


