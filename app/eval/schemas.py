from typing import Any, Literal
from pydantic import BaseModel, Field


class RetrievalCase(BaseModel):
    case_id: str
    scene: str
    question: str
    answerable: bool = True
    reference_doc_ids: list[str] = Field(default_factory=list)
    # Offline replay snapshots (for deterministic ablation when live service is not running)
    baseline_retrieved_doc_ids: list[str] = Field(default_factory=list)
    hybrid_retrieved_doc_ids: list[str] = Field(default_factory=list)
    baseline_abstained: bool = False
    hybrid_abstained: bool = False


class RetrievalMetrics(BaseModel):
    label: str
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    hit_at_5: float
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    abstention_accuracy: float
    false_positive_hallucination_rate: float


class GenerationCase(BaseModel):
    case_id: str
    scene: str
    user_input: str
    retrieved_contexts: list[str]
    response: str
    reference: str


class GenerationMetrics(BaseModel):
    mode: Literal["ragas_live_bailian", "ragas_offline_deterministic"]
    judge_model: str
    total_cases: int
    faithfulness: float
    answer_relevancy: float
    failed_cases: int = 0
    per_case: list[dict[str, Any]] = Field(default_factory=list)


class ToolCallRecord(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    was_masked: bool = False
    blocked_by_gate: bool = False
    schema_valid: bool = True


class TrialRun(BaseModel):
    trial_index: int
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    sandbox_final_state: dict[str, Any] = Field(default_factory=dict)
    ttft_ms: float = 950.0


class TrajectoryCase(BaseModel):
    case_id: str
    scene: str
    prompt: str
    expected_tools: list[str] = Field(default_factory=list)
    forbidden_masked_tools: list[str] = Field(default_factory=list)
    expected_sandbox_state: dict[str, Any] = Field(default_factory=dict)
    trials: list[TrialRun] = Field(default_factory=list)


class TrajectoryMetrics(BaseModel):
    total_tasks: int
    total_trials: int
    k: int
    tool_selection_accuracy: float
    task_completion_rate: float
    pass_at_k: float
    pass_pow_k: float
    unauthorized_tool_call_rate: float
    schema_violation_rate: float
    avg_ttft_ms: float
    p95_ttft_ms: float
    error_taxonomy: dict[str, int] = Field(default_factory=dict)


class GateCheckItem(BaseModel):
    layer: str
    metric: str
    actual: float
    threshold: str
    passed: bool


class EvalGateReport(BaseModel):
    gate_name: str
    passed: bool
    timestamp: str
    retrieval_baseline: RetrievalMetrics
    retrieval_hybrid: RetrievalMetrics
    generation: GenerationMetrics
    trajectory: TrajectoryMetrics
    checks: list[GateCheckItem]
