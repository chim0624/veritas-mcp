import json
from pathlib import Path

from app.eval.gate_runner import run_quality_gate
from app.eval.retrieval_eval import evaluate_retrieval_offline, load_retrieval_cases
from app.eval.trajectory_eval import compute_pass_at_k, compute_pass_pow_k, evaluate_trajectories, load_trajectory_cases

ROOT = Path(__file__).resolve().parent.parent


def test_pass_at_k_vs_pass_pow_k_math():
    """Verify tau-bench pass^k strictly penalizes inconsistency compared to pass@k."""
    assert compute_pass_at_k(n=3, c=2, k=3) == 1.0
    assert compute_pass_pow_k(n=3, c=2, k=3) == 0.0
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
    assert len(hyb.per_case_pass) == 320


def test_trajectory_cost_and_badcase_drilldown():
    cases = load_trajectory_cases(ROOT / "datasets" / "agent_trajectory_sandbox.jsonl")
    tr = evaluate_trajectories(cases, k=3)
    assert tr.total_tasks == 180
    assert tr.total_trials == 540
    assert tr.unauthorized_tool_call_rate == 0.0
    assert tr.pass_at_k > tr.pass_pow_k
    assert tr.error_taxonomy.get("tool_selection_error", 0) > 0
    assert tr.avg_tokens_per_trial > 1500
    assert 0.0 < tr.avg_cost_cny_per_trial < 0.005
    assert len(tr.bad_cases) == 18
    assert all(bc.root_cause_category and bc.root_cause_detail for bc in tr.bad_cases)

    report = run_quality_gate(
        gate_config_path=ROOT / "config" / "eval_gate.yaml",
        retrieval_dataset=ROOT / "datasets" / "retrieval_ablation.jsonl",
        generation_dataset=ROOT / "datasets" / "generation_ragas.jsonl",
        trajectory_dataset=ROOT / "datasets" / "agent_trajectory_sandbox.jsonl",
        ragas_live=False,
        baseline_snapshot=ROOT / "datasets" / "baseline_eval_snapshot.json",
    )
    non_gen_checks = [c for c in report.checks if not c.layer.startswith("Generation")]
    assert all(c.passed for c in non_gen_checks)
    assert report.generation.mode == "ragas_offline_deterministic"
    assert report.generation.total_cases == 100
    assert report.regression_diff is not None
    assert report.regression_diff.regression_count == 0
    assert report.regression_diff.fix_count > 100


def test_deterministic_only_ci_gate_passes():
    report = run_quality_gate(
        gate_config_path=ROOT / "config" / "eval_gate.yaml",
        retrieval_dataset=ROOT / "datasets" / "retrieval_ablation.jsonl",
        generation_dataset=ROOT / "datasets" / "generation_ragas.jsonl",
        trajectory_dataset=ROOT / "datasets" / "agent_trajectory_sandbox.jsonl",
        ragas_live=False,
        deterministic_only=True,
        baseline_snapshot=ROOT / "datasets" / "baseline_eval_snapshot.json",
    )
    assert report.passed is True
    assert len(report.checks) == 10
    assert all(not c.layer.startswith("Generation") for c in report.checks)


def test_regression_guard_blocks_on_regressed_case(tmp_path: Path):
    """Flipping a previously-passing task to fail MUST block the CI gate."""
    orig = json.loads((ROOT / "datasets" / "baseline_eval_snapshot.json").read_text(encoding="utf-8"))
    # Pick a known currently-failing trajectory task and mark it as previously passing in baseline
    orig["case_pass"]["TRJ-008"] = True
    fake_baseline = tmp_path / "regressed_baseline.json"
    fake_baseline.write_text(json.dumps(orig, ensure_ascii=False), encoding="utf-8")

    report = run_quality_gate(
        gate_config_path=ROOT / "config" / "eval_gate.yaml",
        retrieval_dataset=ROOT / "datasets" / "retrieval_ablation.jsonl",
        generation_dataset=ROOT / "datasets" / "generation_ragas.jsonl",
        trajectory_dataset=ROOT / "datasets" / "agent_trajectory_sandbox.jsonl",
        ragas_live=False,
        deterministic_only=True,
        baseline_snapshot=fake_baseline,
    )
    assert report.passed is False
    assert report.regression_diff is not None
    assert report.regression_diff.regression_count == 1
    assert "TRJ-008" in report.regression_diff.regressed_cases
