# Build Note

## Architecture
- **Frontend (`static/index.html`, `static/styles.css`, `static/app.js`)**: Zero-build vanilla HTML/CSS/JS client. Streams upload progress via `XMLHttpRequest`, polls `/api/jobs/{job_id}`, renders synchronized `<canvas>` overlays over the `<video>` element (accounting for `object-fit: contain` letterboxing), supports click-to-seek on every finding and rep bottom marker, and exposes a manual **Tap Bar to Re-Track** fallback and **Re-evaluate with Updated Skill** action.
- **Backend (`app/main.py`)**: FastAPI + background worker persisting `evidence.json`, `report.json`, and uploaded video under `runs/<job_id>/`. Enforces `.mp4/.mov/.webm/.mkv/.avi`, `100 MB`, and `90 s` limits.
- **Reusable Skill (`skill/SKILL.md`, `skill/criteria.yaml`)**: Loaded fresh from disk on every run (`app/skill_loader.py`). Separates 12 `side_view_yes`/`partial` criteria from 4 `no` criteria (`KNEES-OUT`, `STANCE`, `GRIP-WRIST`, `BACK-FLAT`) and tags every tolerance with `threshold_origin` (`document | app_defined | none`).
- **Vision & Rep Pipeline (`app/vision.py`)**:
  - `MediaPipe Pose Landmarker (heavy)` on CPU at up to 15 fps (`max_dim <= 720px`) for speed and smooth landmark visibility scores.
  - Multi-joint L/R separation (`shoulder`, `hip`, `knee`, `ankle`) for `side_view_confidence`.
  - Savitzky-Golay smoothing + `scipy.signal.find_peaks` on torso-normalized hip drop to segment reps and locate bottom frames.
  - 3-tier barbell tracking: manual tap -> Claude Vision (`ANTHROPIC_API_KEY`) -> dark-plate `cv2.distanceTransform` + metallic sleeve refinement + OpenCV CSRT forward/backward tracking.
- **Deterministic Engine & Embedded Agent (`app/engine.py`, `app/assessor.py`)**: Evaluates numeric rules from `criteria.yaml` with `cannot_assess` uncertainty margins, then optionally calls Anthropic Claude (`Prompt B`) constrained by `validate_agent_output()` (one retry on schema/citation/number/origin mismatch) or falls back cleanly to deterministic skill-grounded findings when `ANTHROPIC_API_KEY` is absent.

## Model, Tool & Cost Summary
- **Vision Pose Model**: MediaPipe `pose_landmarker_heavy.task` (29.2 MB, local CPU inference, \$0.00/video).
- **Barbell Tracker**: OpenCV CSRT + `distanceTransform` heuristic (\$0.00/video) or optional Claude Vision 1-frame localization (~1,200 input + ~80 output tokens ≈ \$0.0048/video at Sonnet-tier pricing).
- **Assessor LLM**: Anthropic Claude (configured via `ANTHROPIC_API_KEY`; typical single-video call with 2 reps ≈ 2,500–3,500 input tokens + ~1,200 output tokens ≈ \$0.025–\$0.030/video). When `ANTHROPIC_API_KEY` is unset (as in the local sandbox verification run), the app logs `assessor_mode: "deterministic_fallback"` (`$0.00` runtime cost) and discloses it in the UI.
- **Approximate Build Cost**: Built in ~1 hour of agentic engineering (well inside the 4–6 hour time box); exact actual timestamps are recorded in `TIME_LOG.md`.

## Key Trade-Offs & Known Limitations
1. **Unverified Reference Page Numbers**: The supplied text extract had no PDF page-break markers for reference pages 1–35. `reference_page` is set to `null` (`unverified`) rather than guessed; supplying the original PDF enables filling exact page numbers in `skill/criteria.yaml` without code changes.
2. **Joint Centers vs. Surface Landmarks**: MediaPipe outputs hip and knee joint centers rather than shorts crease and patella top (Fig. 2-1); depth uses an app-defined `±0.03` torso-length `cannot_assess` margin.
3. **Browser-Side Playable Overlays vs. Re-Encoded Video**: Drawing overlays on a synced `<canvas>` avoids `ffmpeg` re-encoding latency (and `ffmpeg` is not installed on this host), while `.mov`/`.avi` uploads may process on the backend even if a browser lacks codec playback support.
4. **CPU Latency & Frame Stride**: Striding to 15 fps keeps 8–12s clips around 15–25s on CPU, though very fast bounce turnarounds can have ±0.067s bottom timestamp quantization.
5. **Rack/Bar-Placement Detection**: `WALKOUT`, `RACK-HEIGHT`, and `BAR-PLACEMENT` default to `cannot_assess` unless explicit rack/bar-to-scapula detection is added.
6. **Disclosed Manual/Fallback Steps**: (a) Manual **Tap Bar to Re-Track** fallback when automatic barbell detection fails or drifts; (b) Deterministic fallback report when `ANTHROPIC_API_KEY` is not set.
