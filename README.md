# Squat Coach AI — Document-Grounded Side-View Squat Analyzer

A consumer-facing barbell squat analysis web application where an inspectable assessment skill (`skill/SKILL.md` and `skill/criteria.yaml`) extracted from the supplied reference chapter (*The Squat*, Figures 2-1 through 2-23) drives every verdict, citation, and coaching cue.

## Features
- **Upload-to-Feedback Flow**: Supports `.mp4`, `.mov`, `.webm`, `.mkv`, `.avi` up to 100 MB / 90 s with live upload + processing progress and clear error states.
- **Synchronized Video Overlays**: Draws MediaPipe Pose Landmarker (heavy) keypoints, hip-vs-knee depth reference plane, back-angle HUD, midfoot plumb line, and tracked barbell path directly onto a synchronized HTML5 `<canvas>`.
- **Repetition Detection & Evidence Seeking**: Segments repetitions from smoothed hip vertical trajectories, locates bottom frames, and lets users click any finding to jump directly to the supporting frame.
- **Document-Driven Skill & Honest Uncertainty**:
  - `skill/criteria.yaml` is read dynamically on every run (editing a rule or threshold and clicking **Re-evaluate with Updated Skill** updates verdicts with zero code edits).
  - Distinguishes `observed` vs. `estimate` metrics and `document` vs. `app_defined` vs. `none` thresholds.
  - Treats `cannot_assess` as a first-class verdict for occluded landmarks, non-side-on camera angles, uncertain borderlines, unverified bar tracking, and criteria that cannot be observed from a side view (`KNEES-OUT`, `STANCE`, `GRIP-WRIST`, `BACK-FLAT`).
- **Disclosed Manual Fallback**: If automatic barbell detection misses or drifts, users can click **Tap Bar to Re-Track** and click directly on the barbell/plate end in any standing frame to re-seed CSRT tracking.

## Setup & Local Launch

### Prerequisites
- `uv` (Python package manager) — provisions Python 3.12 and all dependencies automatically.
- Optional: An Anthropic API key (`ANTHROPIC_API_KEY`) for Claude Vision barbell seeding and narrative finding generation. When omitted, the app discloses the fallback and runs with OpenCV circular plate detection + manual tap + deterministic skill-engine report generation.

### Install & Run
1. Configure environment variables (optional for Claude integration):
   ```powershell
   copy .env.example .env
   # Edit .env and set ANTHROPIC_API_KEY=...
   ```
2. Install dependencies into `.venv`:
   ```powershell
   uv sync --extra local
   ```
3. Ensure `models/pose_landmarker_heavy.task` is present (downloaded during setup; if missing):
   ```powershell
   curl.exe -L -o models/pose_landmarker_heavy.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task
   ```
4. Launch the FastAPI server:
   ```powershell
   uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
5. Open `http://127.0.0.1:8000` in your browser and upload a side-view barbell squat video (e.g. `samples/common_sample.mp4`).

## Deploy to Vercel via GitHub
The repository includes `vercel.json`, `requirements.txt`, `api/index.py`, and `static/browser_cv.js` so it runs cleanly on Vercel without exceeding serverless bundle or upload limits:
- On Vercel (`/api/config` returns `server_cv: false`), the browser runs MediaPipe Pose Landmarker (heavy) + barbell plate tracking locally on your video, then sends only the lightweight JSON evidence to `/api/assess` (`skill/criteria.yaml` engine + optional Claude assessor).
- Locally (`uv run uvicorn app.main:app`), `/api/config` returns `server_cv: true` and uses the Python MediaPipe + OpenCV CSRT backend.

1. Upload all tracked files (excluding `.venv/`, `runs/`, `models/*.task`, `samples/*.mp4`, `.env`, `uv.lock` — already listed in `.gitignore`) to a GitHub repository.
2. In Vercel: **Add New → Project → Import Git Repository**.
3. Keep **Framework Preset** as `Other` (uses `vercel.json`).
4. Optional: Add `ANTHROPIC_API_KEY` under **Project Settings → Environment Variables** (if omitted, the app runs in disclosed deterministic fallback mode).
5. Click **Deploy**.

### Run Automated Tests
```powershell
uv run pytest -v
```

## Environment Variables
- `ANTHROPIC_API_KEY` (optional): Enables Claude Vision early-frame bar localization and Claude JSON assessor agent.
- `ANTHROPIC_MODEL` (optional, default `claude-sonnet-4-20250514`): Shared default Claude model.
- `ANTHROPIC_VISION_MODEL` (optional): Override model for early-frame bar localization.
- `ANTHROPIC_ASSESSOR_MODEL` (optional): Override model for finding generation.
