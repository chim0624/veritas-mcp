from pathlib import Path
from app.eval.gate_runner import run_quality_gate
from app.eval.retrieval_eval import evaluate_retrieval_offline, load_retrieval_cases
from app.eval.trajectory_eval import compute_pass_at_k, compute_pass_pow_k, evaluate_trajectories, load_trajectory_cases

ROOT = Path(__file__).resolve().parent.parent


def test_pass_at_k_vs_pass_pow_k_math():
    """Verify tau-bench pass^k strictly penalizes inconsistency compared to pass@k."""
    # 3 trials, 2 successes: pass@3 = 1.0 (succeeded at least once), pass^3 = 0.0 (not all 3 succeeded)
    assert compute_pass_at_k(n=3, c=2, k=3) == 1.0
    assert compute_pass_pow_k(n=3, c=2, k=3) == 0.0
    # 3 trials, 3 successes: both 1.0
    assert compute_pass_at_k(n=3, c=3, k=3) == 1.0
    assert compute_pass_pow_k(n=3, c=3, k=3) == 1.0


def test_retrieval_bucket_separation():
    cases = load_retrieval_cases(ROOT / "datasets" / "retrieval_ablation.jsonl")
    base = evaluate_retrieval_offline(cases, variant="baseline", k=5)
    hyb = evaluate_retrieval_offline(cases, variant="hybrid", k=5)
    assert base.answerable_cases == 260
    assert base.unanswerable_cases == 60
    assert hyb.recall_at_5 > base.recall_at_5
    assert hyb.mrr > base.mrr
    assert hyb.abstention_accuracy > base.abstention_accuracy


def test_trajectory_and_ci_gate_offline():
    cases = load_trajectory_cases(ROOT / "datasets" / "agent_trajectory_sandbox.jsonl")
    tr = evaluate_trajectories(cases, k=3)
    assert tr.total_tasks == 180
    assert tr.total_trials == 540
    assert tr.unauthorized_tool_call_rate == 0.0
    assert tr.pass_at_k > tr.pass_pow_k
    assert tr.error_taxonomy.get("tool_selection_error", 0) > 0

    report = run_quality_gate(
        gate_config_path=ROOT / "config" / "eval_gate.yaml",
        retrieval_dataset=ROOT / "datasets" / "retrieval_ablation.jsonl",
        generation_dataset=ROOT / "datasets" / "generation_ragas.jsonl",
        trajectory_dataset=ROOT / "datasets" / "agent_trajectory_sandbox.jsonl",
        ragas_live=False,
    )
    # Deterministic layers (Retrieval IR, Abstention, Trajectory, pass^3, Security Guardrail) must all pass
    non_gen_checks = [c for c in report.checks if not c.layer.startswith("Generation")]
    assert all(c.passed for c in non_gen_checks)
    assert report.generation.mode == "ragas_offline_deterministic"
    assert report.generation.total_cases == 100


def test_deterministic_only_ci_gate_passes():
    report = run_quality_gate(
        gate_config_path=ROOT / "config" / "eval_gate.yaml",
        retrieval_dataset=ROOT / "datasets" / "retrieval_ablation.jsonl",
        generation_dataset=ROOT / "datasets" / "generation_ragas.jsonl",
        trajectory_dataset=ROOT / "datasets" / "agent_trajectory_sandbox.jsonl",
        ragas_live=False,
        deterministic_only=True,
    )
    assert report.passed is True
    assert len(report.checks) == 7
    assert all(not c.layer.startswith("Generation") for c in report.checks)
