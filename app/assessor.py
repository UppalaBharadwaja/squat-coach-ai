from __future__ import annotations

import json
import os
import re
from typing import Any

from app.models import (
    AgentRunMetadata,
    AssessmentReport,
    AssessmentSummary,
    EvidencePayload,
    Finding,
    FindingEvidenceRef,
    NonAssessableItem,
    RulePreEvaluation,
)

ASSESSOR_SYSTEM_PROMPT = """You are the assessment agent inside a squat analysis app. You assess barbell squat repetitions strictly against the supplied skill (the criteria list derived from the reference document). You do not use outside squat knowledge to create standards.

RULES
1. Produce one finding per rep per criterion in the skill that is marked side_view_yes or partial. For criteria marked no, produce no per-rep finding; the app lists them separately.
2. Use only criterion ids that exist in the SKILL. Cite the criterion's source exactly as given.
3. result must be meets_standard, does_not_meet_standard, or cannot_assess.
4. Use only numbers that appear in EVIDENCE or PRE_EVALUATIONS. Never compute new thresholds. If the SKILL gives no threshold, describe the observation, do not state a pass/fail limit as a document rule, and set threshold_origin to "app_defined" or "none" as supplied.
5. Return cannot_assess when: the relevant landmarks or the bar have low confidence, the metric falls inside its error margin, the view is not side-on, or the evidence is missing. Say which of these applied.
6. Label estimates as estimates. Never describe an estimate as an exact physical measurement.
7. Feedback must be actionable and grounded in the cited criterion's statement (for example the document's cue about driving the hips up, or knees out). Do not add generic coaching.
8. Keep explanation to two sentences and feedback to one or two. State the uncertainty that affects the conclusion.
9. Also return a short overall summary: what was consistent across reps, the one or two most important issues, and which criteria could not be assessed and why.

OUTPUT
Valid JSON only, matching:
{
  "summary": {
    "consistent_across_reps": string,
    "top_issues": [string, ...],
    "cannot_assess_overview": string
  },
  "findings": [
    {
      "rep": int,
      "criterion_id": string,
      "source": string,
      "result": "meets_standard" | "does_not_meet_standard" | "cannot_assess",
      "evidence": {
        "frame": int,
        "timestamp_s": float,
        "measurement": string,
        "kind": "observed" | "estimate"
      },
      "explanation": string,
      "feedback": string,
      "uncertainty": string,
      "threshold_origin": "document" | "app_defined" | "none"
    }
  ]
}
No prose outside the JSON."""


_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _extract_numbers(text: str) -> list[float]:
    return [float(m.group(0)) for m in _NUM_RE.finditer(text or "")]


def _allowed_numbers_from_evidence(
    evidence: EvidencePayload,
    pre_evals: list[RulePreEvaluation],
) -> set[float]:
    allowed: set[float] = set()
    allowed.add(round(evidence.quality.side_view_confidence, 3))
    allowed.add(round(evidence.quality.mean_landmark_visibility, 3))
    allowed.add(round(evidence.quality.bar_track_coverage, 3))
    for rep in evidence.reps:
        allowed.update([float(rep.rep), float(rep.start_frame), float(rep.bottom_frame), float(rep.end_frame)])
        allowed.update([round(rep.start_s, 3), round(rep.bottom_s, 3), round(rep.end_s, 3)])
        allowed.update([round(rep.bar_track_coverage, 3), round(rep.bar_track_coverage * 100.0, 1)])
        for mv in rep.metrics.values():
            if isinstance(mv.value, (int, float)) and not isinstance(mv.value, bool):
                allowed.add(round(float(mv.value), 3))
                allowed.add(round(float(mv.value), 2))
                allowed.add(round(float(mv.value), 1))
            allowed.add(round(mv.confidence, 3))
    for pe in pre_evals:
        for num in _extract_numbers(pe.measurement):
            allowed.add(round(num, 3))
        if pe.uncertainty_reason:
            for num in _extract_numbers(pe.uncertainty_reason):
                allowed.add(round(num, 3))
    return allowed


def validate_agent_output(
    raw_json: dict[str, Any],
    skill: dict[str, Any],
    evidence: EvidencePayload,
    pre_evals: list[RulePreEvaluation],
) -> list[str]:
    """Validate LLM JSON against skill criteria, evidence numbers, and kind/origin honesty."""
    errors: list[str] = []
    if not isinstance(raw_json, dict):
        return ["Top-level payload must be a JSON object."]

    summary = raw_json.get("summary")
    if not isinstance(summary, dict):
        errors.append("Missing or invalid 'summary' object.")
    else:
        for k in ("consistent_across_reps", "top_issues", "cannot_assess_overview"):
            if k not in summary:
                errors.append(f"Summary missing '{k}'.")

    findings = raw_json.get("findings")
    if not isinstance(findings, list):
        errors.append("Missing or invalid 'findings' list.")
        return errors

    assessable_ids = {c["id"]: c for c in skill.get("assessable_criteria", [])}
    non_assessable_ids = {c["id"] for c in skill.get("non_assessable_criteria", [])}
    rep_ids = {r.rep for r in evidence.reps}
    allowed_nums = _allowed_numbers_from_evidence(evidence, pre_evals)

    seen_pairs: set[tuple[int, str]] = set()
    for idx, f in enumerate(findings):
        if not isinstance(f, dict):
            errors.append(f"Finding[{idx}] is not an object.")
            continue
        rep_num = f.get("rep")
        cid = f.get("criterion_id")
        if rep_num not in rep_ids:
            errors.append(f"Finding[{idx}] invalid rep={rep_num}.")
        if cid in non_assessable_ids:
            errors.append(f"Finding[{idx}] includes non-assessable criterion '{cid}'.")
            continue
        if cid not in assessable_ids:
            errors.append(f"Finding[{idx}] unknown criterion_id '{cid}'.")
            continue

        pair = (int(rep_num or 0), str(cid))
        if pair in seen_pairs:
            errors.append(f"Duplicate finding for rep={rep_num}, criterion={cid}.")
        seen_pairs.add(pair)

        crit = assessable_ids[cid]
        expected_source = crit.get("formatted_source") or ""
        if not f.get("source") or expected_source.split(";")[0] not in str(f.get("source")):
            errors.append(f"Finding[{idx}] source '{f.get('source')}' does not match skill source '{expected_source}'.")

        res = f.get("result")
        if res not in ("meets_standard", "does_not_meet_standard", "cannot_assess"):
            errors.append(f"Finding[{idx}] invalid result '{res}'.")

        expected_origin = crit.get("threshold_origin", "none")
        if f.get("threshold_origin") not in ("document", "app_defined", "none"):
            errors.append(f"Finding[{idx}] invalid threshold_origin '{f.get('threshold_origin')}'.")
        elif expected_origin == "app_defined" and f.get("threshold_origin") == "document":
            errors.append(
                f"Finding[{idx}] claimed threshold_origin='document' for app-defined criterion '{cid}'."
            )

        ev = f.get("evidence")
        if not isinstance(ev, dict):
            errors.append(f"Finding[{idx}] missing evidence object.")
        else:
            expected_kind = crit.get("measurement", {}).get("kind", "estimate")
            if ev.get("kind") != expected_kind:
                errors.append(
                    f"Finding[{idx}] evidence.kind='{ev.get('kind')}' must be '{expected_kind}'."
                )
            meas_str = str(ev.get("measurement", ""))
            for num in _extract_numbers(meas_str):
                if not any(abs(num - a) <= 0.05 for a in allowed_nums):
                    errors.append(
                        f"Finding[{idx}] measurement cites number {num} not found in evidence."
                    )

        for req_txt in ("explanation", "feedback", "uncertainty"):
            if not str(f.get(req_txt, "")).strip():
                errors.append(f"Finding[{idx}] missing non-empty '{req_txt}'.")

    # Ensure every expected (rep, assessable_criterion) pair is present when reps exist
    if evidence.reps:
        expected_pairs = {(r.rep, c["id"]) for r in evidence.reps for c in skill.get("assessable_criteria", [])}
        missing = expected_pairs - seen_pairs
        if missing:
            errors.append(f"Missing {len(missing)} expected (rep, criterion) findings, e.g. {sorted(missing)[:3]}.")

    return errors


def _build_deterministic_report(
    evidence: EvidencePayload,
    skill: dict[str, Any],
    pre_evals: list[RulePreEvaluation],
    non_assessable: list[NonAssessableItem],
    vision_llm_usage: dict[str, Any],
    disclosures: list[str],
    validation_errors: list[str] | None = None,
    attempts: int = 0,
) -> AssessmentReport:
    """Grounded deterministic fallback when Claude API is unavailable or validation fails."""
    criteria_by_id = skill["criteria_by_id"]
    findings: list[Finding] = []
    for pe in pre_evals:
        crit = criteria_by_id[pe.criterion_id]
        if pe.result == "meets_standard":
            expl = (
                f"Estimated {crit['name'].lower()} ({pe.measurement}) satisfies the criterion at "
                f"{pe.timestamp_s:.2f}s (frame {pe.frame})."
            )
        elif pe.result == "does_not_meet_standard":
            expl = (
                f"Estimated {crit['name'].lower()} ({pe.measurement}) did not meet the criterion at "
                f"{pe.timestamp_s:.2f}s (frame {pe.frame})."
            )
        else:
            expl = (
                f"Cannot reliably assess {crit['name'].lower()} at {pe.timestamp_s:.2f}s (frame {pe.frame}): "
                f"{pe.uncertainty_reason or 'insufficient side-view or tracking certainty.'}"
            )

        feedback = pe.coaching_hint or crit.get("statement", "")
        uncertainty = pe.uncertainty_reason or (
            "Computed from 2D MediaPipe pose estimates; joint centers approximate anatomical landmarks."
        )
        findings.append(
            Finding(
                rep=pe.rep,
                criterion_id=pe.criterion_id,
                source=pe.source,
                result=pe.result,
                evidence=FindingEvidenceRef(
                    frame=pe.frame,
                    timestamp_s=pe.timestamp_s,
                    measurement=pe.measurement,
                    kind=pe.kind,
                ),
                explanation=expl,
                feedback=feedback,
                uncertainty=uncertainty,
                threshold_origin=pe.threshold_origin,
            )
        )

    # Summarize
    if not evidence.reps:
        summary = AssessmentSummary(
            consistent_across_reps="No complete squat repetitions were detected in the uploaded clip.",
            top_issues=evidence.quality.warnings or ["Upload a side-view clip showing at least one full squat descent and ascent."],
            cannot_assess_overview="All criteria are unassessable because no repetitions were segmented.",
        )
    else:
        fails = [f for f in findings if f.result == "does_not_meet_standard"]
        passes = [f for f in findings if f.result == "meets_standard"]
        cas = [f for f in findings if f.result == "cannot_assess"]

        fail_by_cid: dict[str, int] = {}
        for f in fails:
            fail_by_cid[f.criterion_id] = fail_by_cid.get(f.criterion_id, 0) + 1

        top_issues = [
            f"{cid}: flagged in {cnt}/{len(evidence.reps)} rep(s)."
            for cid, cnt in sorted(fail_by_cid.items(), key=lambda x: -x[1])[:3]
        ] or ["No clear standard violations were detected among the assessable side-view metrics."]

        consistent_str = (
            f"Analyzed {len(evidence.reps)} repetition(s) (side_view_confidence={evidence.quality.side_view_confidence:.2f}, "
            f"bar_track_coverage={evidence.quality.bar_track_coverage:.0%}). "
            f"Observed {len(passes)} meets_standard, {len(fails)} does_not_meet_standard, and {len(cas)} cannot_assess findings."
        )
        ca_ids = sorted({f.criterion_id for f in cas})
        ca_overview = (
            f"Side-view limits prevented assessing {', '.join(c.id for c in non_assessable)}. "
            + (
                f"Within this clip, {', '.join(ca_ids)} returned cannot_assess due to uncertainty bands, qualitative-only rules, or occlusion."
                if ca_ids
                else ""
            )
        )
        summary = AssessmentSummary(
            consistent_across_reps=consistent_str,
            top_issues=top_issues,
            cannot_assess_overview=ca_overview.strip(),
        )

    v_in = int(vision_llm_usage.get("input_tokens", 0) or 0)
    v_out = int(vision_llm_usage.get("output_tokens", 0) or 0)
    cost = _estimate_claude_cost(v_in, v_out)

    return AssessmentReport(
        summary=summary,
        findings=findings,
        non_assessable_from_side_view=non_assessable,
        metadata=AgentRunMetadata(
            assessor_mode="deterministic_fallback",
            model=vision_llm_usage.get("model"),
            input_tokens=v_in,
            output_tokens=v_out,
            estimated_cost_usd=round(cost, 6),
            validation_attempts=attempts,
            validation_errors=validation_errors or [],
            disclosures=disclosures,
        ),
        raw_pre_evaluations=pre_evals,
    )


def _estimate_claude_cost(input_tokens: int, output_tokens: int) -> float:
    # Approximate Sonnet-tier pricing ($3 / 1M input, $15 / 1M output)
    return (input_tokens * 3.0 + output_tokens * 15.0) / 1_000_000.0


def run_assessment_agent(
    evidence: EvidencePayload,
    skill: dict[str, Any],
    pre_evals: list[RulePreEvaluation],
    non_assessable: list[NonAssessableItem],
    vision_llm_usage: dict[str, Any],
) -> AssessmentReport:
    """Call Claude assessor with strict JSON validation + 1 retry, falling back cleanly if unavailable."""
    disclosures: list[str] = []
    if evidence.quality.bar_init_method == "manual_tap":
        disclosures.append("Barbell tracking was seeded via manual user tap.")
    elif evidence.quality.bar_init_method == "plate_heuristic":
        disclosures.append("Barbell tracking was initialized with OpenCV circular plate heuristic (Claude Vision not used).")
    elif evidence.quality.bar_init_method == "unavailable":
        disclosures.append("Barbell could not be automatically located; barbell criteria marked cannot_assess.")

    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key or not evidence.reps:
        if not api_key:
            disclosures.append(
                "ANTHROPIC_API_KEY is not configured; used deterministic skill-engine fallback instead of Claude narrative assessor."
            )
        return _build_deterministic_report(
            evidence=evidence,
            skill=skill,
            pre_evals=pre_evals,
            non_assessable=non_assessable,
            vision_llm_usage=vision_llm_usage,
            disclosures=disclosures,
        )

    import anthropic

    model = os.getenv("ANTHROPIC_ASSESSOR_MODEL", os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"))
    client = anthropic.Anthropic(api_key=api_key)

    compact_skill = [
        {
            "id": c["id"],
            "name": c.get("name"),
            "statement": c.get("statement"),
            "source": c.get("formatted_source"),
            "assessability": c.get("assessability"),
            "measurement_kind": c.get("measurement", {}).get("kind", "estimate"),
            "document_threshold": c.get("document_threshold"),
            "threshold_origin": c.get("threshold_origin"),
            "app_parameters": c.get("app_parameters"),
        }
        for c in skill.get("assessable_criteria", [])
    ]

    compact_evidence = {
        "video": evidence.video.model_dump(),
        "quality": evidence.quality.model_dump(),
        "reps": [r.model_dump() for r in evidence.reps],
    }
    compact_pre_evals = [pe.model_dump() for pe in pre_evals]

    base_user_msg = (
        "SKILL_CRITERIA:\n"
        + json.dumps(compact_skill, indent=2)
        + "\n\nEVIDENCE:\n"
        + json.dumps(compact_evidence, indent=2)
        + "\n\nDETERMINISTIC_PRE_EVALUATIONS (authoritative verdicts and numbers from criteria.yaml):\n"
        + json.dumps(compact_pre_evals, indent=2)
        + "\n\nGenerate the final JSON output matching the schema. Keep deterministic verdicts, numbers, and threshold_origin consistent."
    )

    total_in = int(vision_llm_usage.get("input_tokens", 0) or 0)
    total_out = int(vision_llm_usage.get("output_tokens", 0) or 0)
    all_val_errors: list[str] = []

    messages: list[dict[str, str]] = [{"role": "user", "content": base_user_msg}]

    for attempt in range(1, 3):
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=4096,
                temperature=0.0,
                system=ASSESSOR_SYSTEM_PROMPT,
                messages=messages,
            )
            total_in += int(getattr(resp.usage, "input_tokens", 0) or 0)
            total_out += int(getattr(resp.usage, "output_tokens", 0) or 0)

            raw_text = "".join(
                block.text for block in resp.content if getattr(block, "type", None) == "text"
            ).strip()
            if "```" in raw_text:
                raw_text = raw_text.split("```")[1]
                if raw_text.lstrip().startswith("json"):
                    raw_text = raw_text.lstrip()[4:]
            parsed = json.loads(raw_text.strip())

            val_errors = validate_agent_output(parsed, skill, evidence, pre_evals)
            if not val_errors:
                findings = [
                    Finding(
                        rep=int(f["rep"]),
                        criterion_id=f["criterion_id"],
                        source=f["source"],
                        result=f["result"],
                        evidence=FindingEvidenceRef(**f["evidence"]),
                        explanation=f["explanation"],
                        feedback=f["feedback"],
                        uncertainty=f["uncertainty"],
                        threshold_origin=f["threshold_origin"],
                    )
                    for f in parsed["findings"]
                ]
                return AssessmentReport(
                    summary=AssessmentSummary(**parsed["summary"]),
                    findings=findings,
                    non_assessable_from_side_view=non_assessable,
                    metadata=AgentRunMetadata(
                        assessor_mode="claude_agent",
                        model=model,
                        input_tokens=total_in,
                        output_tokens=total_out,
                        estimated_cost_usd=round(_estimate_claude_cost(total_in, total_out), 6),
                        validation_attempts=attempt,
                        validation_errors=all_val_errors,
                        disclosures=disclosures,
                    ),
                    raw_pre_evaluations=pre_evals,
                )

            all_val_errors.extend(val_errors)
            messages.append({"role": "assistant", "content": raw_text})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your JSON failed strict schema/grounding validation with these errors:\n- "
                        + "\n- ".join(val_errors)
                        + "\nFix every error and return ONLY valid JSON."
                    ),
                }
            )
        except Exception as exc:
            all_val_errors.append(f"Attempt {attempt} exception: {exc}")
            if attempt == 2:
                break

    disclosures.append(
        "Claude assessor output failed validation or API call; fell back to deterministic skill-engine report."
    )
    return _build_deterministic_report(
        evidence=evidence,
        skill=skill,
        pre_evals=pre_evals,
        non_assessable=non_assessable,
        vision_llm_usage={"model": model, "input_tokens": total_in, "output_tokens": total_out},
        disclosures=disclosures,
        validation_errors=all_val_errors,
        attempts=2,
    )
