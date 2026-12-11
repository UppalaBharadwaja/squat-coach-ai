from __future__ import annotations

from typing import Any

from app.models import (
    EvidencePayload,
    NonAssessableItem,
    RulePreEvaluation,
)
from app.skill_loader import format_source


def evaluate_evidence(
    evidence: EvidencePayload,
    skill: dict[str, Any],
) -> tuple[list[RulePreEvaluation], list[NonAssessableItem]]:
    """Deterministically evaluate every assessable criterion in criteria.yaml per rep."""
    global_cfg = skill.get("global_app_parameters", {})
    min_vis = float(global_cfg.get("min_landmark_visibility", 0.55))
    min_side_conf = float(global_cfg.get("min_side_view_confidence", 0.65))
    min_bar_cov = float(global_cfg.get("min_bar_track_coverage", 0.65))

    side_conf = evidence.quality.side_view_confidence
    side_ok = side_conf >= min_side_conf

    pre_evals: list[RulePreEvaluation] = []

    for rep in evidence.reps:
        for crit in skill.get("assessable_criteria", []):
            cid = crit["id"]
            source_str = crit.get("formatted_source") or format_source(crit)
            meas_cfg = crit.get("measurement", {})
            metric_key = meas_cfg.get("metric", "")
            unit = meas_cfg.get("unit", "")
            kind = meas_cfg.get("kind", "estimate")
            t_origin = crit.get("threshold_origin", "none")
            app_p = crit.get("app_parameters", {})
            cues = crit.get("coaching_cues", {})

            mv = rep.metrics.get(metric_key)
            val = mv.value if mv is not None else None
            conf = mv.confidence if mv is not None else 0.0

            frame_ref = rep.bottom_frame
            ts_ref = rep.bottom_s

            def _meas_text(v: Any) -> str:
                if v is None:
                    return f"{metric_key} unavailable"
                if isinstance(v, float):
                    return f"{v:.3f} {unit}".strip() if abs(v) < 10 else f"{v:.1f} {unit}".strip()
                return f"{v} {unit}".strip()

            # Helper for cannot_assess
            def _ca(reason: str, hint_key: str = "observe") -> RulePreEvaluation:
                return RulePreEvaluation(
                    rep=rep.rep,
                    criterion_id=cid,
                    source=source_str,
                    result="cannot_assess",
                    frame=frame_ref,
                    timestamp_s=ts_ref,
                    measurement=_meas_text(val),
                    kind=kind,
                    threshold_origin=t_origin,
                    uncertainty_reason=reason,
                    coaching_hint=cues.get(hint_key) or crit.get("statement"),
                )

            if rep.mean_landmark_visibility < min_vis:
                pre_evals.append(
                    _ca(
                        f"Rep {rep.rep} has severe occlusion (mean landmark visibility {rep.mean_landmark_visibility:.2f} < {min_vis:.2f})."
                    )
                )
                continue

            if not side_ok and cid not in ("TEMPO", "WALKOUT", "RACK-HEIGHT"):
                pre_evals.append(
                    _ca(
                        f"Camera angle is not sufficiently side-on (side_view_confidence={side_conf:.2f} < {min_side_conf:.2f})."
                    )
                )
                continue

            if val is None or conf < min_vis and cid not in ("HEAD-GAZE", "BAR-PLACEMENT", "WALKOUT", "RACK-HEIGHT"):
                if cid in ("BAR-MIDFOOT", "BAR-PATH") and rep.bar_track_coverage < min_bar_cov:
                    pre_evals.append(
                        _ca(
                            f"Barbell tracking coverage in this rep ({rep.bar_track_coverage:.0%}) is below required {min_bar_cov:.0%}."
                        )
                    )
                else:
                    pre_evals.append(
                        _ca(
                            f"Insufficient landmark/tracking confidence ({conf:.2f} < {min_vis:.2f}) or occluded point."
                        )
                    )
                continue

            # Criterion-specific rule evaluation driven dynamically by criteria.yaml
            if cid == "DEPTH":
                thresh = float(app_p.get("threshold", 0.0))
                band = float(app_p.get("uncertainty_band", 0.03))
                v = float(val)
                if abs(v - thresh) <= band:
                    pre_evals.append(
                        _ca(
                            f"Estimated depth ({v:+.3f} torso lengths) is within the +/-{band:.3f} joint-center vs. crease/patella uncertainty band."
                        )
                    )
                elif v > thresh + band:
                    pre_evals.append(
                        RulePreEvaluation(
                            rep=rep.rep,
                            criterion_id=cid,
                            source=source_str,
                            result="meets_standard",
                            frame=frame_ref,
                            timestamp_s=ts_ref,
                            measurement=f"hip {v:+.3f} torso_lengths relative to knee (+ = below)",
                            kind=kind,
                            threshold_origin=t_origin,
                            uncertainty_reason="Uses MediaPipe hip/knee joint centers as proxies for shorts crease and patella top.",
                            coaching_hint=cues.get("pass"),
                        )
                    )
                else:
                    pre_evals.append(
                        RulePreEvaluation(
                            rep=rep.rep,
                            criterion_id=cid,
                            source=source_str,
                            result="does_not_meet_standard",
                            frame=frame_ref,
                            timestamp_s=ts_ref,
                            measurement=f"hip {v:+.3f} torso_lengths relative to knee (+ = below)",
                            kind=kind,
                            threshold_origin=t_origin,
                            uncertainty_reason="Uses MediaPipe hip/knee joint centers as proxies for shorts crease and patella top.",
                            coaching_hint=cues.get("fail"),
                        )
                    )

            elif cid == "BACK-ANGLE-BOTTOM":
                min_deg = float(app_p.get("min_deg", 30.0))
                max_deg = float(app_p.get("max_deg", 60.0))
                unc = float(app_p.get("uncertainty_deg", 3.0))
                v = float(val)
                if abs(v - min_deg) <= unc or abs(v - max_deg) <= unc:
                    pre_evals.append(
                        _ca(
                            f"Bottom back angle ({v:.1f} deg) falls within +/-{unc:.1f} deg of the app-defined [{min_deg:.0f}, {max_deg:.0f}] deg band."
                        )
                    )
                elif min_deg + unc < v < max_deg - unc:
                    pre_evals.append(
                        RulePreEvaluation(
                            rep=rep.rep,
                            criterion_id=cid,
                            source=source_str,
                            result="meets_standard",
                            frame=frame_ref,
                            timestamp_s=ts_ref,
                            measurement=f"{v:.1f} degrees from horizontal",
                            kind=kind,
                            threshold_origin="app_defined",
                            uncertainty_reason=f"Document specifies ~45 deg without a tolerance; [{min_deg:.0f}, {max_deg:.0f}] deg is app-defined.",
                            coaching_hint=cues.get("pass"),
                        )
                    )
                else:
                    hint_k = "fail_too_vertical" if v > max_deg else "fail_too_horizontal"
                    pre_evals.append(
                        RulePreEvaluation(
                            rep=rep.rep,
                            criterion_id=cid,
                            source=source_str,
                            result="does_not_meet_standard",
                            frame=frame_ref,
                            timestamp_s=ts_ref,
                            measurement=f"{v:.1f} degrees from horizontal",
                            kind=kind,
                            threshold_origin="app_defined",
                            uncertainty_reason=f"Document specifies ~45 deg without a tolerance; [{min_deg:.0f}, {max_deg:.0f}] deg is app-defined.",
                            coaching_hint=cues.get(hint_k),
                        )
                    )

            elif cid == "BACK-ANGLE-ASCENT":
                min_chg = float(app_p.get("min_change_deg", -12.0))
                max_chg = float(app_p.get("max_change_deg", 12.0))
                v = float(val)
                if min_chg <= v <= max_chg:
                    pre_evals.append(
                        RulePreEvaluation(
                            rep=rep.rep,
                            criterion_id=cid,
                            source=source_str,
                            result="meets_standard",
                            frame=frame_ref,
                            timestamp_s=ts_ref,
                            measurement=f"{v:+.1f} deg back-angle change in early ascent",
                            kind=kind,
                            threshold_origin="app_defined",
                            uncertainty_reason="Document provides no numeric angle-change tolerance; +/-12 deg heuristic is app-defined.",
                            coaching_hint=cues.get("pass"),
                        )
                    )
                else:
                    hint_k = "fail_chest_first" if v > max_chg else "fail_flop_forward"
                    pre_evals.append(
                        RulePreEvaluation(
                            rep=rep.rep,
                            criterion_id=cid,
                            source=source_str,
                            result="does_not_meet_standard",
                            frame=frame_ref,
                            timestamp_s=ts_ref,
                            measurement=f"{v:+.1f} deg back-angle change in early ascent",
                            kind=kind,
                            threshold_origin="app_defined",
                            uncertainty_reason="Document provides no numeric angle-change tolerance; +/-12 deg heuristic is app-defined.",
                            coaching_hint=cues.get(hint_k),
                        )
                    )

            elif cid == "BAR-MIDFOOT":
                if rep.bar_track_coverage < min_bar_cov:
                    pre_evals.append(
                        _ca(f"Barbell track coverage ({rep.bar_track_coverage:.0%}) is below {min_bar_cov:.0%}.")
                    )
                    continue
                max_off = float(app_p.get("max_offset_foot_frac", 0.25))
                band = float(app_p.get("uncertainty_band", 0.04))
                v = float(val)
                if abs(v - max_off) <= band:
                    pre_evals.append(
                        _ca(
                            f"Estimated bar-to-midfoot offset ({v:.3f} foot lengths) is within the +/-{band:.2f} uncertainty band around {max_off:.2f}."
                        )
                    )
                elif v < max_off - band:
                    pre_evals.append(
                        RulePreEvaluation(
                            rep=rep.rep,
                            criterion_id=cid,
                            source=source_str,
                            result="meets_standard",
                            frame=frame_ref,
                            timestamp_s=ts_ref,
                            measurement=f"{v:.3f} foot_lengths mean horizontal offset",
                            kind=kind,
                            threshold_origin="app_defined",
                            uncertainty_reason=f"Midfoot is estimated halfway between heel and foot_index; {max_off:.2f} cutoff is app-defined.",
                            coaching_hint=cues.get("pass"),
                        )
                    )
                else:
                    pre_evals.append(
                        RulePreEvaluation(
                            rep=rep.rep,
                            criterion_id=cid,
                            source=source_str,
                            result="does_not_meet_standard",
                            frame=frame_ref,
                            timestamp_s=ts_ref,
                            measurement=f"{v:.3f} foot_lengths mean horizontal offset",
                            kind=kind,
                            threshold_origin="app_defined",
                            uncertainty_reason=f"Midfoot is estimated halfway between heel and foot_index; {max_off:.2f} cutoff is app-defined.",
                            coaching_hint=cues.get("fail"),
                        )
                    )

            elif cid == "BAR-PATH":
                if rep.bar_track_coverage < min_bar_cov:
                    pre_evals.append(
                        _ca(f"Barbell track coverage ({rep.bar_track_coverage:.0%}) is below {min_bar_cov:.0%}.")
                    )
                    continue
                max_exc = float(app_p.get("max_excursion_torso_frac", 0.14))
                band = float(app_p.get("uncertainty_band", 0.02))
                v = float(val)
                if abs(v - max_exc) <= band:
                    pre_evals.append(
                        _ca(
                            f"Horizontal bar excursion ({v:.3f} torso lengths) is within +/-{band:.2f} of the app-defined {max_exc:.2f} limit."
                        )
                    )
                elif v < max_exc - band:
                    pre_evals.append(
                        RulePreEvaluation(
                            rep=rep.rep,
                            criterion_id=cid,
                            source=source_str,
                            result="meets_standard",
                            frame=frame_ref,
                            timestamp_s=ts_ref,
                            measurement=f"{v:.3f} torso_lengths total horizontal excursion",
                            kind=kind,
                            threshold_origin="app_defined",
                            uncertainty_reason=f"Document requires a 'straight vertical line' qualitatively; {max_exc:.2f} torso-length cutoff is app-defined.",
                            coaching_hint=cues.get("pass"),
                        )
                    )
                else:
                    pre_evals.append(
                        RulePreEvaluation(
                            rep=rep.rep,
                            criterion_id=cid,
                            source=source_str,
                            result="does_not_meet_standard",
                            frame=frame_ref,
                            timestamp_s=ts_ref,
                            measurement=f"{v:.3f} torso_lengths total horizontal excursion",
                            kind=kind,
                            threshold_origin="app_defined",
                            uncertainty_reason=f"Document requires a 'straight vertical line' qualitatively; {max_exc:.2f} torso-length cutoff is app-defined.",
                            coaching_hint=cues.get("fail"),
                        )
                    )

            elif cid == "HEELS-FLAT":
                max_lift = float(app_p.get("max_heel_lift_foot_frac", 0.09))
                band = float(app_p.get("uncertainty_band", 0.03))
                v = float(val)
                if abs(v - max_lift) <= band:
                    pre_evals.append(
                        _ca(
                            f"Heel vertical rise ({v:.3f} foot lengths) is within the +/-{band:.2f} keypoint-jitter margin."
                        )
                    )
                elif v < max_lift - band:
                    pre_evals.append(
                        RulePreEvaluation(
                            rep=rep.rep,
                            criterion_id=cid,
                            source=source_str,
                            result="meets_standard",
                            frame=frame_ref,
                            timestamp_s=ts_ref,
                            measurement=f"{v:.3f} foot_lengths max heel lift",
                            kind=kind,
                            threshold_origin="app_defined",
                            uncertainty_reason=f"Heel stability tolerance ({max_lift:.2f} foot lengths) is app-defined.",
                            coaching_hint=cues.get("pass"),
                        )
                    )
                else:
                    pre_evals.append(
                        RulePreEvaluation(
                            rep=rep.rep,
                            criterion_id=cid,
                            source=source_str,
                            result="does_not_meet_standard",
                            frame=frame_ref,
                            timestamp_s=ts_ref,
                            measurement=f"{v:.3f} foot_lengths max heel lift",
                            kind=kind,
                            threshold_origin="app_defined",
                            uncertainty_reason=f"Heel stability tolerance ({max_lift:.2f} foot lengths) is app-defined.",
                            coaching_hint=cues.get("fail"),
                        )
                    )

            elif cid == "TEMPO":
                max_dwell = float(app_p.get("max_dwell_s", 0.65))
                unc_s = float(app_p.get("uncertainty_s", 0.15))
                v = float(val)
                if abs(v - max_dwell) <= unc_s:
                    pre_evals.append(
                        _ca(
                            f"Bottom dwell time ({v:.2f} s) is within +/-{unc_s:.2f} s of the app-defined {max_dwell:.2f} s pause boundary."
                        )
                    )
                elif v < max_dwell - unc_s:
                    pre_evals.append(
                        RulePreEvaluation(
                            rep=rep.rep,
                            criterion_id=cid,
                            source=source_str,
                            result="meets_standard",
                            frame=frame_ref,
                            timestamp_s=ts_ref,
                            measurement=f"{v:.2f} s dwell near bottom",
                            kind=kind,
                            threshold_origin="app_defined",
                            uncertainty_reason=f"Document directs 'immediately come back up' without a second cutoff; {max_dwell:.2f}s threshold is app-defined.",
                            coaching_hint=cues.get("pass"),
                        )
                    )
                else:
                    pre_evals.append(
                        RulePreEvaluation(
                            rep=rep.rep,
                            criterion_id=cid,
                            source=source_str,
                            result="does_not_meet_standard",
                            frame=frame_ref,
                            timestamp_s=ts_ref,
                            measurement=f"{v:.2f} s dwell near bottom",
                            kind=kind,
                            threshold_origin="app_defined",
                            uncertainty_reason=f"Document directs 'immediately come back up' without a second cutoff; {max_dwell:.2f}s threshold is app-defined.",
                            coaching_hint=cues.get("fail"),
                        )
                    )

            elif cid == "KNEE-FWD":
                min_sv = float(app_p.get("min_side_view_confidence", 0.78))
                if side_conf < min_sv:
                    pre_evals.append(
                        _ca(
                            f"Side-view confidence ({side_conf:.2f}) is below {min_sv:.2f} needed to estimate knee-to-toe offset."
                        )
                    )
                else:
                    # Document states 'just a little in front of the toes' with no threshold -> cannot pass/fail without inventing a rule
                    pre_evals.append(
                        _ca(
                            f"Document describes knee position qualitatively ('just a little in front of the toes') with no numerical limit; observed estimate is {float(val):+.3f} foot_lengths beyond toe."
                        )
                    )

            elif cid == "HEAD-GAZE":
                min_h_vis = float(app_p.get("min_head_visibility", 0.70))
                max_up = float(app_p.get("max_upward_pitch_deg", 8.0))
                v = float(val)
                if conf < min_h_vis * 0.6:
                    pre_evals.append(
                        _ca("Head/ear landmarks have low confidence; head pitch cannot be reliably estimated.")
                    )
                elif v > max_up:
                    pre_evals.append(
                        RulePreEvaluation(
                            rep=rep.rep,
                            criterion_id=cid,
                            source=source_str,
                            result="does_not_meet_standard",
                            frame=frame_ref,
                            timestamp_s=ts_ref,
                            measurement=f"{v:+.1f} deg estimated head pitch (+ = tilted up)",
                            kind=kind,
                            threshold_origin="app_defined",
                            uncertainty_reason="Eye gaze itself is not observable from pose landmarks; head pitch is an app-defined proxy.",
                            coaching_hint=cues.get("fail"),
                        )
                    )
                else:
                    pre_evals.append(
                        _ca(
                            f"Estimated head pitch is {v:+.1f} deg (not clearly tilted upward), but actual eye gaze on a floor spot 4-5 ft ahead is not directly observable from pose landmarks."
                        )
                    )

            elif cid == "BAR-PLACEMENT":
                pre_evals.append(
                    _ca(
                        "Side-view weight plates and arm occlusion prevent reliably distinguishing low-bar placement below the scapular spine from high-bar placement."
                    )
                )

            elif cid in ("WALKOUT", "RACK-HEIGHT"):
                pre_evals.append(
                    _ca(
                        "Pose-only side-view analysis cannot reliably detect rack J-hook height or verify unrack/rerack step direction without explicit rack localization."
                    )
                )

            else:
                pre_evals.append(_ca("Criterion evaluation rule not configured."))

    non_assessable: list[NonAssessableItem] = []
    for crit in skill.get("non_assessable_criteria", []):
        non_assessable.append(
            NonAssessableItem(
                id=crit["id"],
                name=crit.get("name", crit["id"]),
                source=crit.get("formatted_source") or format_source(crit),
                reason=crit.get("cannot_assess_reason", "Not assessable from a side-view camera angle."),
            )
        )

    return pre_evals, non_assessable
