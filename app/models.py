from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


MetricKind = Literal["observed", "estimate"]
VerdictResult = Literal["meets_standard", "does_not_meet_standard", "cannot_assess"]
ThresholdOrigin = Literal["document", "app_defined", "none"]


class LandmarkPoint(BaseModel):
    x: float  # normalized [0, 1] image x
    y: float  # normalized [0, 1] image y
    visibility: float = 0.0
    kind: MetricKind = "observed"


class BarPoint(BaseModel):
    x: float  # normalized [0, 1]
    y: float  # normalized [0, 1]
    confidence: float = 0.0
    source: Literal["claude_vision_csrt", "manual_tap_csrt", "heuristic_csrt", "none"] = "none"
    kind: MetricKind = "estimate"


class FrameOverlay(BaseModel):
    frame: int
    timestamp_s: float
    landmarks: dict[str, LandmarkPoint] = Field(default_factory=dict)
    bar: BarPoint | None = None
    midfoot_x: float | None = None
    back_angle_deg: float | None = None
    hip_below_knee_norm: float | None = None
    rep: int | None = None
    is_bottom: bool = False


class MetricValue(BaseModel):
    value: float | bool | str | None
    unit: str
    kind: MetricKind
    confidence: float
    notes: str | None = None


class RepEvidence(BaseModel):
    rep: int
    start_frame: int
    bottom_frame: int
    end_frame: int
    start_s: float
    bottom_s: float
    end_s: float
    min_landmark_visibility: float
    mean_landmark_visibility: float
    bar_track_coverage: float
    metrics: dict[str, MetricValue]


class VideoInfo(BaseModel):
    filename: str
    width: int
    height: int
    fps: float
    duration_s: float
    frames: int
    processed_frames: int
    frame_stride: int


class QualityInfo(BaseModel):
    side_view_confidence: float
    facing_direction: Literal["left", "right", "unknown"]
    mean_landmark_visibility: float
    bar_track_coverage: float
    bar_init_method: Literal["claude_vision", "manual_tap", "plate_heuristic", "unavailable"]
    bar_init_box_norm: list[float] | None = None  # [x, y, w, h]
    warnings: list[str] = Field(default_factory=list)


class EvidencePayload(BaseModel):
    video: VideoInfo
    quality: QualityInfo
    reps: list[RepEvidence]
    frames: list[FrameOverlay]


class RulePreEvaluation(BaseModel):
    rep: int
    criterion_id: str
    source: str
    result: VerdictResult
    frame: int
    timestamp_s: float
    measurement: str
    kind: MetricKind
    threshold_origin: ThresholdOrigin
    uncertainty_reason: str | None = None
    coaching_hint: str | None = None


class FindingEvidenceRef(BaseModel):
    frame: int
    timestamp_s: float
    measurement: str
    kind: MetricKind


class Finding(BaseModel):
    rep: int
    criterion_id: str
    source: str
    result: VerdictResult
    evidence: FindingEvidenceRef
    explanation: str
    feedback: str
    uncertainty: str
    threshold_origin: ThresholdOrigin


class AssessmentSummary(BaseModel):
    consistent_across_reps: str
    top_issues: list[str]
    cannot_assess_overview: str


class NonAssessableItem(BaseModel):
    id: str
    name: str
    source: str
    reason: str


class AgentRunMetadata(BaseModel):
    assessor_mode: Literal["claude_agent", "deterministic_fallback"]
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    validation_attempts: int = 0
    validation_errors: list[str] = Field(default_factory=list)
    disclosures: list[str] = Field(default_factory=list)


class AssessmentReport(BaseModel):
    summary: AssessmentSummary
    findings: list[Finding]
    non_assessable_from_side_view: list[NonAssessableItem]
    metadata: AgentRunMetadata
    raw_pre_evaluations: list[RulePreEvaluation] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
