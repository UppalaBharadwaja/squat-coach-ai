from __future__ import annotations

import base64
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Literal

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_cache"))

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
from scipy.signal import find_peaks, savgol_filter

from app.models import (
    BarPoint,
    EvidencePayload,
    FrameOverlay,
    LandmarkPoint,
    MetricValue,
    QualityInfo,
    RepEvidence,
    VideoInfo,
)

BASE_DIR = Path(__file__).resolve().parent.parent
POSE_MODEL_PATH = BASE_DIR / "models" / "pose_landmarker_heavy.task"

# MediaPipe 33-keypoint indices
MP_IDX = {
    "nose": 0,
    "left_eye": 2,
    "right_eye": 5,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}

SIDE_KEYS = [
    "ear",
    "shoulder",
    "elbow",
    "wrist",
    "hip",
    "knee",
    "ankle",
    "heel",
    "foot_index",
]


def _create_csrt_tracker() -> Any:
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        return cv2.legacy.TrackerCSRT_create()
    raise RuntimeError("OpenCV CSRT tracker is unavailable; install opencv-contrib-python.")


def _smooth_series(values: np.ndarray, valid_mask: np.ndarray, effective_fps: float) -> np.ndarray:
    """Interpolate brief low-visibility gaps and apply Savitzky-Golay smoothing."""
    n = len(values)
    if n < 5 or valid_mask.sum() < 3:
        return values.copy()

    idx = np.arange(n)
    interp = np.interp(idx, idx[valid_mask], values[valid_mask])
    win = max(5, int(round(0.25 * effective_fps)))
    if win % 2 == 0:
        win += 1
    win = min(win, n if n % 2 == 1 else n - 1)
    if win < 5:
        return interp
    return savgol_filter(interp, window_length=win, polyorder=2)


def _locate_bar_with_claude(
    frame_bgr: np.ndarray,
    shoulder_xy_norm: tuple[float, float] | None,
) -> tuple[tuple[float, float, float, float] | None, dict[str, Any]]:
    """Ask Claude Vision to locate the barbell sleeve / plate center on a standing frame."""
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        return None, {"used": False, "reason": "ANTHROPIC_API_KEY not set"}

    try:
        import anthropic

        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return None, {"used": False, "reason": "JPEG encode failed"}

        b64 = base64.standard_b64encode(buf.tobytes()).decode("utf-8")
        model = os.getenv("ANTHROPIC_VISION_MODEL", os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"))
        hint = ""
        if shoulder_xy_norm is not None:
            hint = (
                f" Hint: the lifter's visible shoulder landmark is near "
                f"(x={shoulder_xy_norm[0]:.3f}, y={shoulder_xy_norm[1]:.3f})."
            )

        prompt = (
            "Locate the center of the barbell end/plate sleeve resting on the lifter's upper back in this side-view frame. "
            "If plates are visible on the end of the barbell, return the center of the circular plate/sleeve (where the bar passes through). "
            "If no barbell is clearly visible or the lifter is doing an unweighted squat, set bar_found=false.\n"
            f"{hint}\n"
            "Return ONLY valid JSON with keys: "
            '{"bar_found": bool, "x_norm": float, "y_norm": float, "box_size_norm": float, "reason": str}. '
            "x_norm and y_norm must be in [0.0, 1.0] (origin top-left). box_size_norm should be around 0.06 to 0.14."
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
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        raw_text = "".join(
            block.text for block in resp.content if getattr(block, "type", None) == "text"
        ).strip()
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
            "raw": parsed,
        }
        if not parsed.get("bar_found"):
            return None, usage

        x = float(parsed["x_norm"])
        y = float(parsed["y_norm"])
        s = float(parsed.get("box_size_norm", 0.08))
        s = max(0.05, min(0.18, s))
        if not (0.02 <= x <= 0.98 and 0.02 <= y <= 0.98):
            return None, usage
        return (x, y, s, s), usage
    except Exception as exc:
        return None, {"used": True, "error": str(exc)}


def _refine_sleeve_center(
    frame_bgr: np.ndarray,
    cx_px: float,
    cy_px: float,
    search_r_px: float,
) -> tuple[float, float] | None:
    """Refine plate center to the bright metallic sleeve/hub strictly enclosed inside a dark plate."""
    h, w = frame_bgr.shape[:2]
    r = max(8, int(search_r_px))
    x1 = max(0, int(cx_px - r))
    y1 = max(0, int(cy_px - r))
    x2 = min(w, int(cx_px + r))
    y2 = min(h, int(cy_px + r))
    if x2 - x1 < 14 or y2 - y1 < 14:
        return None

    patch = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    # Require majority of surrounding pixels to be dark bumper-plate rubber
    if float(np.mean(patch < 65)) < 0.62:
        return None

    # Bright metallic inner hub inside dark rubber (ignore faint rubber glare <145)
    thresh = max(145.0, float(np.percentile(patch, 95)))
    mask = (patch >= thresh).astype(np.uint8)
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if num_labels <= 1:
        return None

    ph, pw = patch.shape
    pcx, pcy = pw / 2.0, ph / 2.0
    best_pt = None
    best_score = -1e9
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bx, by, bw_c, bh_c, _ = stats[lbl]
        # Must NOT touch the patch boundary (prevents snapping to background outside plate)
        if bx <= 1 or by <= 1 or (bx + bw_c) >= pw - 1 or (by + bh_c) >= ph - 1:
            continue
        if area < 4 or area > (patch.size * 0.18):
            continue
        mx, my = centroids[lbl]
        dist = math.hypot(mx - pcx, my - pcy)
        score = -dist + 0.05 * min(area, 60)
        if score > best_score:
            best_score = score
            best_pt = (x1 + float(mx), y1 + float(my))
    return best_pt


def _locate_bar_heuristic(
    frame_bgr: np.ndarray,
    shoulder_xy_norm: tuple[float, float] | None,
    torso_len_norm: float,
) -> tuple[float, float, float, float] | None:
    """Fallback CV heuristic: detect dark circular bumper plate or Hough circle near shoulder."""
    if shoulder_xy_norm is None or torso_len_norm <= 0.05:
        return None

    h, w = frame_bgr.shape[:2]
    sx, sy = shoulder_xy_norm[0] * w, shoulder_xy_norm[1] * h
    t_px = torso_len_norm * min(w, h)
    rad_roi = int(max(55, min(max(w, h) * 0.45, t_px * 0.90)))

    x1 = max(0, int(sx - rad_roi))
    y1 = max(0, int(sy - rad_roi))
    x2 = min(w, int(sx + rad_roi))
    y2 = min(h, int(sy + rad_roi))
    if x2 - x1 < 30 or y2 - y1 < 30:
        return None

    roi = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)

    # Strategy A: Dark bumper-plate disk via distance transform (immune to attached rack posts/arms)
    dark_mask = (roi < 55).astype(np.uint8) * 255
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    dark_closed = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, k_close)
    dist_map = cv2.distanceTransform(dark_closed, cv2.DIST_L2, 5)
    num_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(dark_closed)
    best_disk = None
    best_disk_score = -1e9
    min_r_disk = max(12.0, t_px * 0.16)
    for lbl in range(1, num_lbl):
        comp_mask = (lbl_map == lbl)
        comp_dist = dist_map * comp_mask
        _, max_r_val, _, max_loc = cv2.minMaxLoc(comp_dist)
        if max_r_val < min_r_disk:
            continue
        gx, gy = x1 + float(max_loc[0]), y1 + float(max_loc[1])
        d = math.hypot(gx - sx, gy - sy)
        if d > t_px * 0.60:
            continue
        score = float(max_r_val) / max(1.0, t_px) - (d / max(1.0, t_px))
        if score > best_disk_score:
            best_disk_score = score
            best_disk = (gx, gy, float(max_r_val))

    if best_disk is not None:
        gx, gy, cr = best_disk
        refined = _refine_sleeve_center(frame_bgr, gx, gy, search_r_px=max(14.0, cr * 0.55))
        if refined is not None:
            gx, gy = refined
        box_w = max(0.08, min(0.32, (2.05 * cr) / w))
        box_h = max(0.08, min(0.32, (2.05 * cr) / h))
        return (gx / w, gy / h, box_w, box_h)

    # Strategy B: HoughCircles fallback for light-colored or smaller plates
    roi_blur = cv2.GaussianBlur(roi, (7, 7), 1.5)
    min_r = max(12, int(t_px * 0.14))
    max_r = max(min_r + 12, int(t_px * 0.70))
    circles = cv2.HoughCircles(
        roi_blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, min_r),
        param1=90,
        param2=28,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is not None and len(circles[0]) > 0:
        best = None
        best_dist = 1e9
        for cx, cy, cr in circles[0]:
            gx, gy = x1 + float(cx), y1 + float(cy)
            d = math.hypot(gx - sx, gy - sy)
            if d < best_dist and d <= t_px * 0.55:
                best_dist = d
                best = (gx, gy, float(cr))
        if best is not None:
            gx, gy, cr = best
            box_w = max(0.08, min(0.30, (2.0 * cr) / w))
            box_h = max(0.08, min(0.30, (2.0 * cr) / h))
            return (gx / w, gy / h, box_w, box_h)
    return None


def _track_bar_across_frames(
    frames_bgr: list[np.ndarray],
    seed_idx: int,
    seed_box_norm: tuple[float, float, float, float],
    shoulder_series: list[tuple[float, float] | None],
    torso_len_norm: float,
    source_label: Literal["claude_vision_csrt", "manual_tap_csrt", "heuristic_csrt"],
) -> list[BarPoint | None]:
    """Run CSRT forward and backward from seed_idx with shoulder-proximity validation."""
    n = len(frames_bgr)
    if n == 0:
        return []

    h, w = frames_bgr[0].shape[:2]
    cx, cy, bw_n, bh_n = seed_box_norm
    bw = max(18, int(round(bw_n * w)))
    bh = max(18, int(round(bh_n * h)))
    bx = max(0, min(w - bw - 1, int(round(cx * w - bw / 2))))
    by = max(0, min(h - bh - 1, int(round(cy * h - bh / 2))))
    init_rect = (bx, by, bw, bh)

    results: list[BarPoint | None] = [None] * n

    def _validate_and_make(idx: int, ok: bool, rect: tuple[float, float, float, float], prev_xy: tuple[float, float] | None) -> tuple[BarPoint, tuple[float, float] | None]:
        if not ok:
            return BarPoint(x=0.0, y=0.0, confidence=0.0, source=source_label), prev_xy
        rx, ry, rw, rh = rect
        cx_px = rx + rw / 2.0
        cy_px = ry + rh / 2.0
        # Snap to bright metallic sleeve inside dark plate when visible
        snapped = _refine_sleeve_center(frames_bgr[idx], cx_px, cy_px, search_r_px=max(14.0, min(rw, rh) * 0.36))
        if snapped is not None:
            cx_px, cy_px = snapped
        elif source_label == "heuristic_csrt" and shoulder_series[idx] is not None:
            re_box = _locate_bar_heuristic(frames_bgr[idx], shoulder_series[idx], torso_len_norm)
            if re_box is not None:
                cx_px, cy_px = re_box[0] * w, re_box[1] * h
        px = cx_px / w
        py = cy_px / h
        if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
            return BarPoint(x=px, y=py, confidence=0.0, source=source_label), prev_xy

        conf = 0.90
        sh = shoulder_series[idx]
        if sh is not None and torso_len_norm > 0.05:
            dist_sh = math.hypot(px - sh[0], py - sh[1]) / torso_len_norm
            if dist_sh > 0.75:
                conf = 0.0
            elif dist_sh > 0.50:
                conf = 0.45

        if prev_xy is not None and torso_len_norm > 0.05:
            jump = math.hypot(px - prev_xy[0], py - prev_xy[1]) / torso_len_norm
            if jump > 0.35:
                conf = min(conf, 0.25)

        return BarPoint(x=round(px, 5), y=round(py, 5), confidence=round(conf, 3), source=source_label), (px, py)

    # Seed point
    seed_pt, seed_xy = _validate_and_make(seed_idx, True, init_rect, None)
    results[seed_idx] = seed_pt

    # Forward pass
    if seed_idx < n - 1:
        fwd = _create_csrt_tracker()
        fwd.init(frames_bgr[seed_idx], init_rect)
        prev = seed_xy
        for i in range(seed_idx + 1, n):
            ok, rect = fwd.update(frames_bgr[i])
            bp, prev = _validate_and_make(i, ok, rect, prev)
            results[i] = bp

    # Backward pass
    if seed_idx > 0:
        bwd = _create_csrt_tracker()
        bwd.init(frames_bgr[seed_idx], init_rect)
        prev = seed_xy
        for i in range(seed_idx - 1, -1, -1):
            ok, rect = bwd.update(frames_bgr[i])
            bp, prev = _validate_and_make(i, ok, rect, prev)
            results[i] = bp

    # Light temporal smoothing on valid bar trajectory to remove single-frame snap jitter
    valid_idx = [i for i, bp in enumerate(results) if bp is not None and bp.confidence >= 0.5]
    if len(valid_idx) >= 5:
        bx_arr = np.array([results[i].x for i in valid_idx], dtype=float)
        by_arr = np.array([results[i].y for i in valid_idx], dtype=float)
        bx_s = savgol_filter(bx_arr, window_length=5, polyorder=2)
        by_s = savgol_filter(by_arr, window_length=5, polyorder=2)
        for pos, fi in enumerate(valid_idx):
            results[fi].x = round(float(bx_s[pos]), 5)
            results[fi].y = round(float(by_s[pos]), 5)

    return results


def extract_video_evidence(
    video_path: Path,
    manual_bar_tap: dict[str, float] | None = None,
    max_process_fps: float = 15.0,
    max_duration_s: float = 90.0,
    progress_cb: Callable[[int, str], None] | None = None,
) -> tuple[EvidencePayload, dict[str, Any]]:
    """Run MediaPipe Pose Landmarker (heavy), rep segmentation, and barbell tracking."""
    if not POSE_MODEL_PATH.exists():
        raise FileNotFoundError(f"MediaPipe Pose Landmarker model not found at {POSE_MODEL_PATH}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path.name}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Video stream has invalid dimensions.")

    duration_s = (total_frames / fps) if total_frames > 0 else 0.0
    if duration_s > max_duration_s:
        cap.release()
        raise ValueError(
            f"Video duration ({duration_s:.1f}s) exceeds the {max_duration_s:.0f}s limit."
        )

    stride = max(1, int(round(fps / max_process_fps))) if fps > max_process_fps else 1
    effective_fps = fps / stride

    frames_bgr: list[np.ndarray] = []
    frame_indices: list[int] = []
    timestamps_ms: list[int] = []

    if progress_cb:
        progress_cb(12, "Decoding video frames...")

    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % stride == 0:
            # Downscale oversized frames (>720p) for fast CPU inference while preserving aspect ratio
            max_dim = max(frame.shape[0], frame.shape[1])
            if max_dim > 720:
                scale = 720.0 / max_dim
                frame = cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)))
            frames_bgr.append(frame)
            frame_indices.append(idx)
            timestamps_ms.append(int(round(idx * 1000.0 / fps)))
        idx += 1
        if idx / fps > max_duration_s + 1.0:
            cap.release()
            raise ValueError(f"Video duration exceeds {max_duration_s:.0f}s limit.")

    cap.release()
    actual_frames = idx
    duration_s = actual_frames / fps if actual_frames > 0 else 0.0
    if len(frames_bgr) < 10:
        raise ValueError("Video is too short to analyze (fewer than 10 frames).")

    proc_h, proc_w = frames_bgr[0].shape[:2]

    if progress_cb:
        progress_cb(25, "Running MediaPipe Pose Landmarker (heavy)...")

    base_options = mp_python.BaseOptions(model_asset_path=str(POSE_MODEL_PATH))
    options = mp_vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )

    raw_poses: list[list[Any] | None] = []
    with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
        for i, frame in enumerate(frames_bgr):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(mp_img, timestamps_ms[i])
            raw_poses.append(res.pose_landmarks[0] if res.pose_landmarks else None)
            if progress_cb and i % max(1, len(frames_bgr) // 6) == 0:
                pct = 25 + int(30 * (i + 1) / len(frames_bgr))
                progress_cb(pct, f"Extracting pose landmarks ({i + 1}/{len(frames_bgr)} frames)...")

    detected_count = sum(1 for p in raw_poses if p is not None)
    if detected_count < max(5, int(0.3 * len(frames_bgr))):
        raise ValueError(
            f"Pose landmarks could only be detected in {detected_count}/{len(frames_bgr)} frames. "
            "Ensure one full lifter is clearly visible from the side."
        )

    # Determine dominant camera-facing side ("left" or "right" body side) and facing direction
    left_vis, right_vis = [], []
    lr_sep_ratios = []
    face_dx = []

    for lm_list in raw_poses:
        if lm_list is None:
            continue
        lv = np.mean([lm_list[MP_IDX[f"left_{k}"]].visibility for k in ("shoulder", "hip", "knee", "ankle")])
        rv = np.mean([lm_list[MP_IDX[f"right_{k}"]].visibility for k in ("shoulder", "hip", "knee", "ankle")])
        left_vis.append(lv)
        right_vis.append(rv)

        # Estimate torso length in normalized image coordinates (aspect-corrected using proc_w, proc_h)
        ls, rs = lm_list[MP_IDX["left_shoulder"]], lm_list[MP_IDX["right_shoulder"]]
        lh, rh = lm_list[MP_IDX["left_hip"]], lm_list[MP_IDX["right_hip"]]
        lk, rk = lm_list[MP_IDX["left_knee"]], lm_list[MP_IDX["right_knee"]]
        la, ra = lm_list[MP_IDX["left_ankle"]], lm_list[MP_IDX["right_ankle"]]
        mid_sh_y = 0.5 * (ls.y + rs.y) * proc_h
        mid_hp_y = 0.5 * (lh.y + rh.y) * proc_h
        mid_sh_x = 0.5 * (ls.x + rs.x) * proc_w
        mid_hp_x = 0.5 * (lh.x + rh.x) * proc_w
        torso_px = math.hypot(mid_hp_x - mid_sh_x, mid_hp_y - mid_sh_y)
        if torso_px > 25.0:
            sh_sep = abs(ls.x - rs.x) * proc_w / torso_px
            hp_sep = abs(lh.x - rh.x) * proc_w / torso_px
            kn_sep = abs(lk.x - rk.x) * proc_w / torso_px
            ak_sep = abs(la.x - ra.x) * proc_w / torso_px
            lr_sep_ratios.append(0.20 * sh_sep + 0.30 * hp_sep + 0.25 * kn_sep + 0.25 * ak_sep)

        # Facing direction from foot_index vs heel and nose vs ear
        mean_heel_x = 0.5 * (lm_list[MP_IDX["left_heel"]].x + lm_list[MP_IDX["right_heel"]].x)
        mean_toe_x = 0.5 * (lm_list[MP_IDX["left_foot_index"]].x + lm_list[MP_IDX["right_foot_index"]].x)
        face_dx.append(mean_toe_x - mean_heel_x)

    mean_lv = float(np.mean(left_vis)) if left_vis else 0.0
    mean_rv = float(np.mean(right_vis)) if right_vis else 0.0
    near_side = "left" if mean_lv >= mean_rv else "right"

    median_face_dx = float(np.median(face_dx)) if face_dx else 0.0
    if median_face_dx > 0.01:
        facing_direction: Literal["left", "right", "unknown"] = "right"
    elif median_face_dx < -0.01:
        facing_direction = "left"
    else:
        facing_direction = "unknown"

    # Compute side-view confidence from left/right shoulder, hip, knee & ankle separation.
    # True side profile has median_lr_sep <= 0.13; 45-deg oblique is ~0.20+; front view is >0.35.
    median_lr_sep = float(np.median(lr_sep_ratios)) if lr_sep_ratios else 0.5
    if median_lr_sep <= 0.13:
        side_view_conf = 0.94
    elif median_lr_sep <= 0.20:
        side_view_conf = 0.94 - (median_lr_sep - 0.13) * (0.39 / 0.07)
    else:
        side_view_conf = max(0.10, 0.55 - (median_lr_sep - 0.20) * 1.4)
    side_view_conf = round(float(side_view_conf), 3)

    # Extract & smooth near-side keypoint trajectories (plus nose)
    n_proc = len(frames_bgr)
    tracked_names = SIDE_KEYS + ["nose"]
    series_x: dict[str, np.ndarray] = {}
    series_y: dict[str, np.ndarray] = {}
    series_vis: dict[str, np.ndarray] = {}

    for name in tracked_names:
        mp_key = "nose" if name == "nose" else f"{near_side}_{name}"
        kidx = MP_IDX[mp_key]
        xs = np.zeros(n_proc, dtype=float)
        ys = np.zeros(n_proc, dtype=float)
        vs = np.zeros(n_proc, dtype=float)
        for i, lm_list in enumerate(raw_poses):
            if lm_list is not None:
                lm = lm_list[kidx]
                xs[i] = float(lm.x)
                ys[i] = float(lm.y)
                vs[i] = float(lm.visibility)
        valid = vs >= 0.35
        series_x[name] = _smooth_series(xs, valid, effective_fps)
        series_y[name] = _smooth_series(ys, valid, effective_fps)
        series_vis[name] = vs

    # Compute standing torso length in pixels (median of top 25% most upright frames)
    torso_lengths_px = np.hypot(
        (series_x["shoulder"] - series_x["hip"]) * proc_w,
        (series_y["shoulder"] - series_y["hip"]) * proc_h,
    )
    standing_torso_px = float(np.percentile(torso_lengths_px, 85)) if n_proc > 0 else 100.0
    standing_torso_px = max(30.0, standing_torso_px)
    torso_len_norm = standing_torso_px / min(proc_w, proc_h)

    # Compute standing foot length in pixels
    foot_lengths_px = np.abs(series_x["foot_index"] - series_x["heel"]) * proc_w
    standing_foot_px = float(np.percentile(foot_lengths_px, 80)) if n_proc > 0 else 40.0
    standing_foot_px = max(18.0, standing_foot_px)

    # Standing baseline hip and heel heights
    hip_y_px = series_y["hip"] * proc_h
    standing_hip_y_px = float(np.percentile(hip_y_px, 12))
    hip_drop_norm = (hip_y_px - standing_hip_y_px) / standing_torso_px

    # Heel baseline: standing frames where hip_drop_norm < 0.15
    standing_mask = hip_drop_norm < 0.15
    if standing_mask.sum() >= 3:
        heel_baseline_y_px = float(np.median(series_y["heel"][standing_mask] * proc_h))
    else:
        heel_baseline_y_px = float(np.percentile(series_y["heel"] * proc_h, 85))

    if progress_cb:
        progress_cb(60, "Segmenting squat repetitions...")

    # Segment repetitions from smoothed hip drop signal
    min_rep_dist = max(4, int(round(0.9 * effective_fps)))
    peaks, _ = find_peaks(hip_drop_norm, prominence=0.28, distance=min_rep_dist)

    rep_bounds: list[tuple[int, int, int]] = []
    for p_idx, b_idx in enumerate(peaks):
        # Find start: walk backward until hip_drop_norm reaches local minimum or <= 0.12
        prev_limit = int(peaks[p_idx - 1]) if p_idx > 0 else 0
        s_idx = int(b_idx)
        while s_idx > prev_limit:
            if hip_drop_norm[s_idx] <= 0.10:
                break
            if s_idx > prev_limit + 1 and hip_drop_norm[s_idx - 1] > hip_drop_norm[s_idx] and hip_drop_norm[s_idx] < 0.22:
                break
            s_idx -= 1

        # Find end: walk forward until hip_drop_norm returns <= 0.10 or local minimum before next peak
        next_limit = int(peaks[p_idx + 1]) if p_idx < len(peaks) - 1 else n_proc - 1
        e_idx = int(b_idx)
        while e_idx < next_limit:
            if hip_drop_norm[e_idx] <= 0.10:
                break
            if e_idx < next_limit - 1 and hip_drop_norm[e_idx + 1] > hip_drop_norm[e_idx] and hip_drop_norm[e_idx] < 0.22:
                break
            e_idx += 1

        if e_idx - s_idx >= max(4, int(round(0.6 * effective_fps))):
            rep_bounds.append((s_idx, int(b_idx), e_idx))

    # Barbell initialization and tracking
    if progress_cb:
        progress_cb(70, "Locating and tracking barbell...")

    # Pick an early standing frame with high shoulder visibility as seed frame
    standing_candidates = [i for i in range(n_proc) if hip_drop_norm[i] < 0.18 and series_vis["shoulder"][i] >= 0.6]
    seed_idx = standing_candidates[min(len(standing_candidates) - 1, max(0, len(standing_candidates) // 5))] if standing_candidates else 0
    shoulder_series = [
        (float(series_x["shoulder"][i]), float(series_y["shoulder"][i]))
        if series_vis["shoulder"][i] >= 0.4
        else None
        for i in range(n_proc)
    ]

    bar_init_method: Literal["claude_vision", "manual_tap", "plate_heuristic", "unavailable"] = "unavailable"
    bar_init_box: tuple[float, float, float, float] | None = None
    bar_source_label: Literal["claude_vision_csrt", "manual_tap_csrt", "heuristic_csrt", "none"] = "none"
    vision_llm_usage: dict[str, Any] = {"used": False}

    if manual_bar_tap is not None:
        tap_frame_target = int(manual_bar_tap.get("frame", frame_indices[seed_idx]))
        # Map original video frame index to closest processed index
        seed_idx = int(np.argmin(np.abs(np.array(frame_indices) - tap_frame_target)))
        bar_init_box = (
            float(manual_bar_tap["x_norm"]),
            float(manual_bar_tap["y_norm"]),
            0.08,
            0.08,
        )
        bar_init_method = "manual_tap"
        bar_source_label = "manual_tap_csrt"
    else:
        cl_box, vision_llm_usage = _locate_bar_with_claude(
            frames_bgr[seed_idx],
            shoulder_series[seed_idx],
        )
        if cl_box is not None:
            bar_init_box = cl_box
            bar_init_method = "claude_vision"
            bar_source_label = "claude_vision_csrt"
        else:
            # Try several candidate frames and pick the seed where plate + metallic hub is cleanest
            best_h = None
            sample_cands = standing_candidates[::max(1, len(standing_candidates) // 5)][:5] if standing_candidates else [seed_idx]
            for c_idx in sample_cands:
                h_box = _locate_bar_heuristic(frames_bgr[c_idx], shoulder_series[c_idx], torso_len_norm)
                if h_box is not None:
                    best_h = (c_idx, h_box)
                    # Prefer a candidate whose center snaps to a bright metallic sleeve
                    ch, cw = frames_bgr[c_idx].shape[:2]
                    if _refine_sleeve_center(frames_bgr[c_idx], h_box[0] * cw, h_box[1] * ch, 24.0) is not None:
                        break
            if best_h is not None:
                seed_idx, bar_init_box = best_h
                bar_init_method = "plate_heuristic"
                bar_source_label = "heuristic_csrt"

    if bar_init_box is not None and bar_source_label != "none":
        bar_points = _track_bar_across_frames(
            frames_bgr=frames_bgr,
            seed_idx=seed_idx,
            seed_box_norm=bar_init_box,
            shoulder_series=shoulder_series,
            torso_len_norm=torso_len_norm,
            source_label=bar_source_label,
        )
    else:
        bar_points = [None] * n_proc

    # Build per-frame overlays
    frame_to_rep: dict[int, int] = {}
    bottom_set: set[int] = set()
    for r_i, (s_i, b_i, e_i) in enumerate(rep_bounds, start=1):
        bottom_set.add(b_i)
        for fi in range(s_i, e_i + 1):
            frame_to_rep[fi] = r_i

    overlays: list[FrameOverlay] = []
    for i in range(n_proc):
        lms: dict[str, LandmarkPoint] = {}
        for k in tracked_names:
            lms[k] = LandmarkPoint(
                x=round(float(series_x[k][i]), 5),
                y=round(float(series_y[k][i]), 5),
                visibility=round(float(series_vis[k][i]), 3),
                kind="observed",
            )
        # Back angle wrt horizontal floor (0 = horizontal, 90 = vertical)
        dx_torso = (series_x["shoulder"][i] - series_x["hip"][i]) * proc_w
        dy_torso = (series_y["hip"][i] - series_y["shoulder"][i]) * proc_h  # positive when shoulder is above hip
        back_ang = math.degrees(math.atan2(max(1e-6, dy_torso), max(1e-6, abs(dx_torso))))
        # Hip below knee normalized by torso length (positive = hip center below knee center)
        hbk_norm = ((series_y["hip"][i] - series_y["knee"][i]) * proc_h) / standing_torso_px

        midfoot_x = None
        if series_vis["heel"][i] >= 0.4 and series_vis["foot_index"][i] >= 0.4:
            midfoot_x = round(0.5 * (float(series_x["heel"][i]) + float(series_x["foot_index"][i])), 5)

        overlays.append(
            FrameOverlay(
                frame=frame_indices[i],
                timestamp_s=round(frame_indices[i] / fps, 3),
                landmarks=lms,
                bar=bar_points[i],
                midfoot_x=midfoot_x,
                back_angle_deg=round(back_ang, 2),
                hip_below_knee_norm=round(hbk_norm, 4),
                rep=frame_to_rep.get(i),
                is_bottom=(i in bottom_set),
            )
        )

    # Compute per-rep evidence metrics
    if progress_cb:
        progress_cb(85, "Computing per-rep biomechanical metrics...")

    reps_evidence: list[RepEvidence] = []
    for r_i, (s_i, b_i, e_i) in enumerate(rep_bounds, start=1):
        rep_slice = slice(s_i, e_i + 1)
        core_keys = ("shoulder", "hip", "knee", "ankle", "heel", "foot_index")
        vis_vals = [float(np.mean(series_vis[k][rep_slice])) for k in core_keys]
        min_vis = float(min(vis_vals))
        mean_vis = float(np.mean(vis_vals))

        # Bar coverage inside rep
        rep_bars = bar_points[rep_slice]
        valid_bars = [bp for bp in rep_bars if bp is not None and bp.confidence >= 0.5]
        bar_cov = len(valid_bars) / max(1, len(rep_bars))

        # 1. Depth at bottom frame
        hbk_bottom = float(overlays[b_i].hip_below_knee_norm or 0.0)
        depth_vis = float(min(series_vis["hip"][b_i], series_vis["knee"][b_i]))

        # 2. Back angle at bottom frame
        back_bottom = float(overlays[b_i].back_angle_deg or 0.0)
        torso_vis = float(min(series_vis["shoulder"][b_i], series_vis["hip"][b_i]))

        # 3. Ascent back-angle change (first 40% of ascent duration from b_i to e_i)
        ascent_len = max(2, e_i - b_i)
        early_end = min(e_i, b_i + max(2, int(round(0.40 * ascent_len))))
        early_back = float(overlays[early_end].back_angle_deg or back_bottom)
        ascent_angle_change = early_back - back_bottom

        # 4. Bar-midfoot offset
        foot_vis = float(min(np.mean(series_vis["heel"][rep_slice]), np.mean(series_vis["foot_index"][rep_slice])))
        if bar_cov >= 0.5 and foot_vis >= 0.4:
            offsets = []
            for j in range(s_i, e_i + 1):
                bp = bar_points[j]
                mf = overlays[j].midfoot_x
                if bp is not None and bp.confidence >= 0.5 and mf is not None:
                    offsets.append(abs(bp.x - mf) * proc_w / standing_foot_px)
            bar_midfoot_val = round(float(np.mean(offsets)), 3) if offsets else None
            bar_midfoot_conf = round(min(bar_cov, foot_vis, side_view_conf), 3)
        else:
            bar_midfoot_val = None
            bar_midfoot_conf = round(bar_cov, 3)

        # 5. Bar path horizontal range
        if bar_cov >= 0.5:
            bxs = [bp.x * proc_w for bp in valid_bars]
            bar_range_norm = round(float((max(bxs) - min(bxs)) / standing_torso_px), 3)
            bar_path_conf = round(min(bar_cov, side_view_conf), 3)
        else:
            bar_range_norm = None
            bar_path_conf = round(bar_cov, 3)

        # 6. Heel lift (upward rise relative to standing baseline)
        heel_lift_px = heel_baseline_y_px - (series_y["heel"][rep_slice] * proc_h)
        max_heel_lift_foot = round(float(max(0.0, np.max(heel_lift_px)) / standing_foot_px), 3)

        # 7. Bottom dwell time (frames within 0.03 torso lengths of bottom hip height)
        bottom_hip_norm = float(hip_drop_norm[b_i])
        near_bottom_count = int(np.sum(hip_drop_norm[rep_slice] >= (bottom_hip_norm - 0.03)))
        bottom_dwell_s = round(near_bottom_count / effective_fps, 2)

        # 8. Knee past toe at bottom
        if facing_direction == "right":
            k_past_t = (series_x["knee"][b_i] - series_x["foot_index"][b_i]) * proc_w / standing_foot_px
        elif facing_direction == "left":
            k_past_t = (series_x["foot_index"][b_i] - series_x["knee"][b_i]) * proc_w / standing_foot_px
        else:
            k_past_t = abs(series_x["knee"][b_i] - series_x["foot_index"][b_i]) * proc_w / standing_foot_px

        # 9. Head pitch proxy (ear -> nose relative to horizontal, positive = tilted up)
        head_vis = float(min(series_vis["ear"][b_i], series_vis["nose"][b_i]))
        dx_head = abs(series_x["nose"][b_i] - series_x["ear"][b_i]) * proc_w
        dy_head = (series_y["ear"][b_i] - series_y["nose"][b_i]) * proc_h  # positive if nose is higher than ear
        head_pitch_deg = round(math.degrees(math.atan2(dy_head, max(1e-6, dx_head))), 1)

        # 10. Bar vertical offset vs shoulder (rarely distinguishable from side)
        bp_bot = bar_points[b_i]
        bar_sh_y = None
        if bp_bot is not None and bp_bot.confidence >= 0.5:
            bar_sh_y = round(float(((bp_bot.y - series_y["shoulder"][b_i]) * proc_h) / standing_torso_px), 3)

        metrics = {
            "hip_below_knee_norm": MetricValue(
                value=round(hbk_bottom, 3),
                unit="torso_lengths",
                kind="estimate",
                confidence=round(min(depth_vis, side_view_conf), 3),
                notes="Hip joint center minus knee joint center divided by standing torso length (+ = below parallel).",
            ),
            "back_angle_bottom_deg": MetricValue(
                value=round(back_bottom, 1),
                unit="degrees",
                kind="estimate",
                confidence=round(min(torso_vis, side_view_conf), 3),
                notes="Angle between hip-shoulder line and horizontal floor (90° = vertical, 45° = target incline).",
            ),
            "ascent_back_angle_change_deg": MetricValue(
                value=round(ascent_angle_change, 1),
                unit="degrees",
                kind="estimate",
                confidence=round(min(torso_vis, side_view_conf) * 0.85, 3),
                notes="Change in torso angle over first 40% of ascent (+ = chest rising first, - = torso pitching forward).",
            ),
            "bar_midfoot_mean_abs_offset_foot_frac": MetricValue(
                value=bar_midfoot_val,
                unit="foot_lengths",
                kind="estimate",
                confidence=bar_midfoot_conf,
                notes="Mean |bar_x - midfoot_x| / foot_length across the rep.",
            ),
            "bar_path_horizontal_range_norm": MetricValue(
                value=bar_range_norm,
                unit="torso_lengths",
                kind="estimate",
                confidence=bar_path_conf,
                notes="Total horizontal barbell excursion / standing torso length.",
            ),
            "max_heel_lift_foot_frac": MetricValue(
                value=max_heel_lift_foot,
                unit="foot_lengths",
                kind="estimate",
                confidence=round(float(np.mean(series_vis["heel"][rep_slice])), 3),
                notes="Maximum upward heel movement relative to standing baseline.",
            ),
            "bottom_dwell_s": MetricValue(
                value=bottom_dwell_s,
                unit="seconds",
                kind="estimate",
                confidence=round(depth_vis, 3),
                notes="Time spent within 0.03 torso lengths of bottom depth.",
            ),
            "knee_past_toe_foot_frac": MetricValue(
                value=round(float(k_past_t), 3),
                unit="foot_lengths",
                kind="estimate",
                confidence=round(min(float(series_vis["knee"][b_i]), float(series_vis["foot_index"][b_i]), side_view_conf) * 0.8, 3),
                notes="Signed forward distance of knee beyond toe landmark at bottom.",
            ),
            "head_pitch_deg": MetricValue(
                value=head_pitch_deg,
                unit="degrees",
                kind="estimate",
                confidence=round(min(head_vis, side_view_conf) * 0.6, 3),
                notes="Coarse ear-to-nose pitch proxy; actual eye gaze is not observable.",
            ),
            "bar_to_shoulder_y_norm": MetricValue(
                value=bar_sh_y,
                unit="torso_lengths",
                kind="estimate",
                confidence=0.25 if bar_sh_y is not None else 0.0,
                notes="Side-view plates typically obscure exact scapular spine position.",
            ),
            "walkout_observed": MetricValue(
                value=False,
                unit="boolean",
                kind="observed",
                confidence=0.2,
                notes="Rack hooks/walkout phase are not automatically verified by pose-only detection.",
            ),
            "rack_visible": MetricValue(
                value=False,
                unit="boolean",
                kind="observed",
                confidence=0.2,
                notes="Rack height requires explicit rack J-hook detection.",
            ),
        }

        reps_evidence.append(
            RepEvidence(
                rep=r_i,
                start_frame=frame_indices[s_i],
                bottom_frame=frame_indices[b_i],
                end_frame=frame_indices[e_i],
                start_s=round(frame_indices[s_i] / fps, 2),
                bottom_s=round(frame_indices[b_i] / fps, 2),
                end_s=round(frame_indices[e_i] / fps, 2),
                min_landmark_visibility=round(min_vis, 3),
                mean_landmark_visibility=round(mean_vis, 3),
                bar_track_coverage=round(bar_cov, 3),
                metrics=metrics,
            )
        )

    # Overall quality indicators & honest warnings
    mean_lm_vis = round(float(np.mean([float(np.mean(series_vis[k])) for k in ("shoulder", "hip", "knee", "ankle", "heel", "foot_index")])), 3)
    valid_total_bars = sum(1 for bp in bar_points if bp is not None and bp.confidence >= 0.5)
    overall_bar_cov = round(valid_total_bars / max(1, n_proc), 3)

    warnings: list[str] = []
    if side_view_conf < 0.65:
        warnings.append(
            f"Camera does not appear to be side-on (side_view_confidence={side_view_conf:.2f}, "
            f"left/right shoulder-hip separation={median_lr_sep:.2f} torso lengths). Side-view angles and depth are downgraded to cannot_assess."
        )
    if len(reps_evidence) == 0:
        warnings.append("No complete squat repetitions were detected in the hip trajectory.")
    if bar_init_method == "unavailable":
        warnings.append(
            "Barbell/plate could not be located automatically. Barbell criteria will be marked cannot_assess unless you click the barbell in the video to seed tracking."
        )
    elif overall_bar_cov < 0.65:
        warnings.append(
            f"Barbell tracker coverage was low ({overall_bar_cov:.0%}). You can click the bar end in the player to re-seed tracking."
        )

    evidence = EvidencePayload(
        video=VideoInfo(
            filename=video_path.name,
            width=proc_w,
            height=proc_h,
            fps=round(fps, 3),
            duration_s=round(duration_s, 2),
            frames=actual_frames,
            processed_frames=n_proc,
            frame_stride=stride,
        ),
        quality=QualityInfo(
            side_view_confidence=side_view_conf,
            facing_direction=facing_direction,
            mean_landmark_visibility=mean_lm_vis,
            bar_track_coverage=overall_bar_cov,
            bar_init_method=bar_init_method,
            bar_init_box_norm=[round(v, 4) for v in bar_init_box] if bar_init_box else None,
            warnings=warnings,
        ),
        reps=reps_evidence,
        frames=overlays,
    )
    return evidence, vision_llm_usage
