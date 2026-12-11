from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml


BASE_DIR = Path(__file__).resolve().parent.parent
SKILL_DIR = BASE_DIR / "skill"
SKILL_MD_PATH = SKILL_DIR / "SKILL.md"
CRITERIA_YAML_PATH = SKILL_DIR / "criteria.yaml"


def format_source(criterion: dict[str, Any]) -> str:
    """Format exact source string from criterion metadata without inventing page numbers."""
    src = criterion.get("source", {})
    section = src.get("section", "The Squat")
    figs = src.get("figures") or []
    ref_page = src.get("reference_page")
    parts = [section]
    if figs:
        parts.append(", ".join(figs))
    if ref_page is not None:
        parts.append(f"ref. p. {ref_page}")
    else:
        parts.append("ref. p. unverified (PDF page markers absent)")
    return "; ".join(parts)


def load_skill(
    criteria_path: Path = CRITERIA_YAML_PATH,
    skill_md_path: Path = SKILL_MD_PATH,
) -> dict[str, Any]:
    """Load criteria.yaml and SKILL.md fresh from disk so rule edits apply immediately."""
    with criteria_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    skill_md = ""
    if skill_md_path.exists():
        skill_md = skill_md_path.read_text(encoding="utf-8")

    criteria_by_id: dict[str, dict[str, Any]] = {}
    assessable_criteria: list[dict[str, Any]] = []
    non_assessable_criteria: list[dict[str, Any]] = []

    for c in data.get("criteria", []):
        c_copy = dict(c)
        c_copy["formatted_source"] = format_source(c_copy)
        criteria_by_id[c_copy["id"]] = c_copy
        if c_copy.get("assessability") in ("side_view_yes", "partial"):
            assessable_criteria.append(c_copy)
        else:
            non_assessable_criteria.append(c_copy)

    return {
        "document": data.get("document", {}),
        "global_app_parameters": data.get("global_app_parameters", {}),
        "criteria": data.get("criteria", []),
        "criteria_by_id": criteria_by_id,
        "assessable_criteria": assessable_criteria,
        "non_assessable_criteria": non_assessable_criteria,
        "skill_markdown": skill_md,
    }
