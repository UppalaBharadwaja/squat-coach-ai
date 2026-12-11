---
name: squat-biomechanics-assessor
description: >-
  Reusable assessment skill derived from the supplied Starting Strength squat
  reference chapter ("The Squat", Figures 2-1 through 2-23). Evaluates side-view
  barbell squat videos strictly against documented criteria and explicitly flags
  non-assessable criteria and app-defined tolerances.
---

# Squat Assessment Skill (Reference-Grounded)

This skill encodes the barbell squat standards from the supplied reference document (`The Squat`, Figures 2-1 through 2-23). Every assessment must be driven by `skill/criteria.yaml` and the evidence produced by the vision pipeline.

> **Citation Note on Reference Pages:** The supplied text extract contains complete chapter prose and figure captions (Figures 2-1 to 2-23) without page-break markers for reference pages 1–35. Citations therefore specify exact section headings and figure numbers, with `reference_page` left `null` until verified against the paginated PDF.

## Core Grounding Rules

1. **Document-first verdicts:** Never invent coaching rules outside `criteria.yaml`.
2. **Distinguish document rules from app tolerances:** When the document gives a qualitative standard or approximate number (e.g., "~45 degrees", "over the middle of the foot", "straight vertical line") without a tolerance band, any numeric threshold used by the app is explicitly tagged `threshold_origin: app_defined` in `criteria.yaml` and must be disclosed to the user.
3. **Observed vs. Estimate:** Pose landmarks (`shoulder`, `hip`, `knee`, `ankle`, `heel`, `foot_index`, `ear`, `nose`) are joint/anatomical proxies, not skin-surface creases or patella tops. Metrics computed from them (depth plane, back angle, bar-to-midfoot offset) are **estimates**, never direct physical measurements.
4. **Prefer `cannot_assess` over invented precision:** Return `cannot_assess` whenever:
   - The criterion requires a front, rear, or top camera angle (`assessability: no`).
   - Required landmarks have low visibility or occlusion.
   - The camera angle is not sufficiently side-on.
   - The bar tracker coverage is below the required threshold for bar criteria.
   - The metric falls inside the app-defined uncertainty/error margin around a boundary.

## Side-View Assessability Summary

### Assessable (`side_view_yes`) or Partially Assessable (`partial`)
- **DEPTH** (`side_view_yes`, estimate): Hip crease (point B, Fig. 2-1) drops below the top of the patella (point A, Fig. 2-1). Uses hip/knee joint centers with an uncertainty margin.
- **BACK-ANGLE-BOTTOM** (`side_view_yes`, estimate): Inclined torso (~45°, Fig. 2-13) rather than vertical or collapsed horizontal. App-defined tolerance band.
- **BACK-ANGLE-ASCENT** (`partial`, estimate): Hips drive straight up out of the bottom (Fig. 2-14); chest does not rise first (too vertical) and torso does not flop forward (Fig. 2-22).
- **BAR-MIDFOOT** (`side_view_yes` if bar tracked, estimate): Barbell stays vertically aligned over the midfoot (arch between heel and toe, Fig. 2-5, 2-6).
- **BAR-PATH** (`side_view_yes` if bar tracked, estimate): Vertical path with minimal horizontal excursion (Fig. 2-3).
- **HEELS-FLAT** (`side_view_yes`, estimate): Heels remain on the floor (no heel lift, Fig. 2-13).
- **TEMPO** (`side_view_yes`, estimate): Immediate turnaround out of the bottom without pausing ("Adding the bar").
- **KNEE-FWD** (`partial`, estimate): Knees "just a little in front of the toes" at bottom (Fig. 2-13); qualitative only.
- **HEAD-GAZE** (`partial`, low confidence): Chin slightly down, looking at floor 4–5 ft ahead (Fig. 2-15, 2-16). Eye gaze itself is not directly observable; only coarse head-pitch proxy.
- **BAR-PLACEMENT** (`partial`, mostly `cannot_assess`): Bar seated below spine of the scapula (Fig. 2-19, 2-20); rarely distinguishable reliably from side view.
- **WALKOUT** (`partial`): One step back out of rack with both feet under bar, walk forward to rerack (Fig. 2-21). Only assessable if rack/walkout appears in clip.
- **RACK-HEIGHT** (`partial`): Mid-sternum rack setting ("Adding the bar"). Only assessable if rack hooks are visible.

### Not Assessable from a Side View (`no`)
Listed separately in the UI so users understand physical camera limits:
- **KNEES-OUT**: Requires front/oblique view to see whether knees track parallel to toes.
- **STANCE**: Requires front or overhead view to verify shoulder-width heels and ~30° toe-out angle (Fig. 2-12).
- **GRIP-WRIST**: Requires rear/oblique view to inspect grip width on knurling, thumbs-over-bar, and straight wrists (Fig. 2-17, 2-18).
- **BACK-FLAT**: 2D pose keypoints connect hip to shoulder with a straight segment and cannot detect lumbar/thoracic flexion or extension curvature.
