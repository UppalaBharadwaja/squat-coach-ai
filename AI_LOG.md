# AI Usage Account

## What Was Delegated to AI
- **Skill Extraction & Schema Design**: Structured the supplied chapter text (*The Squat*, Figures 2-1 through 2-23) into `skill/SKILL.md` and `skill/criteria.yaml`, separating document-stated criteria from `app_defined` tolerances and non-assessable side-view limits.
- **Backend & Vision Pipeline**: Built `app/vision.py` (MediaPipe Pose Landmarker heavy, Savitzky-Golay smoothing, `scipy.signal.find_peaks` rep segmentation, Claude Vision / OpenCV bumper-plate + CSRT barbell tracking), `app/engine.py` (YAML-driven evaluator), `app/assessor.py` (Prompt B Claude JSON assessor + strict validator + deterministic fallback), and `app/main.py` (FastAPI background job pipeline).
- **Frontend & Verification Tooling**: Built the vanilla HTML/CSS/JS upload-to-playback UI (`static/`) with aspect-ratio-accurate `<canvas>` overlay synchronization and manual tap-to-seed barbell re-tracking, plus `tests/test_pipeline.py` and contact-sheet visual verification scripts.

## What Was Inspected & Verified Manually
- **Document Grounding**: Cross-checked every criterion in `skill/criteria.yaml` against the supplied text. Verified that reference page numbers (1–35) were not present in the pasted text extract and explicitly recorded `reference_page: null` rather than guessing page numbers.
- **Visual Frame Overlays**: Generated and inspected multi-frame contact sheets (`common_sample_verify.jpg`, `hard_non_side_verify.jpg`, `hard_occluded_verify.jpg`) to verify joint keypoint placement, midfoot plumb line alignment, bottom-frame selection, and barbell sleeve tracking.
- **Edge-Case & Validator Checks**: Verified via automated tests that editing `skill/criteria.yaml` flips verdicts without code changes, and that `validate_agent_output()` rejects invented criterion IDs, ungrounded numbers, and dishonest `observed`/`document` labels.

## Meaningful Mistakes Caught and Corrected
1. **45° Oblique Camera View Scored `side_view_confidence = 0.94` (False Positive)**:
   - *What happened*: Testing on `samples/hard_front_view.mp4` (a 45° oblique barbell back squat where both plates and both feet are visible side-by-side) initially returned `side_view_confidence = 0.94`. Inspection of raw MediaPipe coordinates showed that the far shoulder was occluded behind the torso (`sh_sep = 0.178`) and hip centers stayed close (`hp_sep = 0.143`), fooling the original `0.5 * sh_sep + 0.5 * hp_sep` formula — whereas knee and ankle separations were 3–5× larger (`kn_sep = 0.238–0.332`, `ak_sep = 0.238–0.336`) than in the true side-view sample (`kn_sep = 0.006–0.107`, `ak_sep = 0.018–0.094`).
   - *Fix*: Updated `app/vision.py` to compute `0.20 * sh + 0.30 * hp + 0.25 * kn + 0.25 * ak` and calibrated the side-view cutoff so oblique views trigger the non-side-view warning and downgrade side-view metrics to `cannot_assess`.

2. **Barbell Tracker Snapping to Forearm Skin / Rack Upright Glare**:
   - *What happened*: Visual inspection of the first `common_sample_verify.jpg` showed the yellow barbell marker sitting below-left of the plate on the lifter's forearm (`bar_mf = 0.626`), because `HoughCircles` merged dark plate pixels with the adjacent squat rack upright and the bright-hub snap (`thresh = 105`) locked onto skin/glare near the patch edge.
   - *Fix*: Replaced contour enclosing-circle detection with `cv2.distanceTransform` on dark rubber segmentation (invariant to attached thin rack posts), raised the metallic hub brightness threshold to `145` with strict patch-boundary containment, added per-frame plate re-anchoring, and smoothed valid bar coordinates with a 5-point Savitzky-Golay filter.

3. **Hallucinated `0.0°` Back Angle on Occluded Footage**:
   - *What happened*: On `samples/hard_occluded.mp4` (`mean_landmark_visibility = 0.256`), MediaPipe assigned high confidence to one isolated keypoint while hallucinating the occluded hip, producing a bogus `does_not_meet_standard` (`0.0°`) verdict instead of `cannot_assess`.
   - *Fix*: Added a rep-level occlusion gate in `app/engine.py` (`rep.mean_landmark_visibility < min_vis` -> all criteria for that rep return `cannot_assess`).
