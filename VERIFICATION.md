# Verification Report

## 1. Common Sample Verification (`samples/common_sample.mp4`)
- **Source**: `https://www.youtube.com/shorts/TRvg083BrXY` (`608x1080` original, processed at `405x720`, `30.003 fps`, `7.87s`, `236` frames, stride `2`).
- **Repetition Count & Bottom Frames (Manual vs. App)**:
  - Manual count: 2 back-squat repetitions.
  - App output: 2 repetitions — Rep 1 (`start=18 / 0.60s`, `bottom=64 / 2.13s`, `end=102 / 3.40s`) and Rep 2 (`start=140 / 4.67s`, `bottom=188 / 6.27s`, `end=224 / 7.47s`). Exact match.
- **Landmark Placement Check** (visually verified on 10 sampled frames in contact sheets):
  - `ear`, `shoulder`, `hip`, `knee`, `ankle`, `heel`, `foot_index`, and cyan midfoot plumb line align cleanly with the lifter's near-side joints (`mean_landmark_visibility = 0.942`, `side_view_confidence = 0.94`, `facing_direction = left`).
- **Barbell Tracking Check**:
  - Initial `HoughCircles` + `thresh=105` hub heuristic missed onto the lifter's forearm (`bar_mf = 0.626`).
  - After switching to dark-disk `cv2.distanceTransform` + `thresh=145` enclosed hub snap + Savitzky-Golay smoothing, 8/10 inspected frames locked dead-center on the metallic barbell sleeve (`bar_track_coverage = 96.6%`). Minor 2-frame (~25px) rim drift occurred on two upright standing frames (`F16`, `F100`) where the plate crossed behind the dark rack upright.
- **Hand-Check vs. App Values at Bottom Frames (`F64` & `F188`)**:
  - **Depth**: Visually both reps sit right around parallel (Rep 1 hairline below, Rep 2 right at/hairline above). App reported `+0.014` (Rep 1) and `-0.024` (Rep 2) torso lengths — both inside the `±0.030` joint-center vs. shorts-crease/patella-top uncertainty band, returning `cannot_assess` instead of guessing.
  - **Back Angle**: Visually ~55°–57° (high-bar / Olympic-shoe upright squat). App reported `55.5°` (Rep 1) and `56.8°` (Rep 2) -> `meets_standard` against the app-defined `[30°, 60°]` band (`threshold_origin: app_defined`).
  - **Bar-Midfoot & Bar Path**: Visually the sleeve sits over the midfoot while standing (`F140`, `F224`: `bar_x = 0.605–0.617` vs `midfoot_x = 0.602`) and shifts slightly forward toward the toes at the bottom (`F64`, `F188`: `bar_x = 0.516–0.550`). App reported `bar_midfoot = 0.376` (Rep 1, `does_not_meet_standard`) and `0.286` (Rep 2, `cannot_assess` inside margin) and `bar_path = 0.264 / 0.266` (`does_not_meet_standard`, `app_defined`).
- **Source Grounding & Rule-Change Check**:
  - Verified 3 sample findings (`DEPTH` -> *Squat Depth – Safety and Importance*, Fig. 2-1, Fig. 2-10; `BACK-ANGLE-BOTTOM` -> *Loaded Human Movement; Generating hip drive*, Fig. 2-5, Fig. 2-13; `BAR-PATH` -> *Loaded Human Movement*, Fig. 2-3).
  - Verified via automated test (`test_yaml_threshold_change_flips_verdict`) that editing `DEPTH` `threshold` in the skill data flips Rep `hip_below_knee_norm = 0.10` from `meets_standard` to `does_not_meet_standard` with zero code edits.

## 2. Difficult / Unsuitable Recordings
1. **45° Oblique Angle (`samples/hard_front_view.mp4`, YouTube `-bJIpOq-LWk`)**:
   - Visually a ~45° oblique back squat where both weight plates and both feet are separated horizontally.
   - Initial shoulder+hip separation wrongly gave `side_view_confidence = 0.94`; updated 4-joint separation (`shoulder`, `hip`, `knee`, `ankle`) lowers `side_view_confidence` below `0.65`, triggers the non-side-view warning, and downgrades side-view angle/depth/bar-midfoot findings to `cannot_assess`.
2. **Mixed Edited Clip (`samples/hard_non_side.mp4`, YouTube `Q1Ypb8ZNzI4`)**:
   - Contains cutaways between cropped leg close-ups and side-view front squats.
   - `bar_init_method = unavailable` (`bar_track_coverage = 0.0`), so `BAR-MIDFOOT`, `BAR-PATH`, and `BAR-PLACEMENT` all returned `cannot_assess` and emitted the manual-tap barbell warning.
3. **Severely Occluded / Cropped Clip (`samples/hard_occluded.mp4`, synthetic rack-pillar & lower-crop occlusion)**:
   - `mean_landmark_visibility = 0.256`. With the rep-level visibility guard (`mean_landmark_visibility < 0.55`), **36/36** per-rep findings returned `cannot_assess`.
