"""Layer 3: τ-bench Style Trajectory, Sandbox State Assertion & pass@k vs pass^k Evaluator.

Key methodological rigor:
- Separates `pass@k` (at least 1 success in k runs -> capability upper bound) from
  `pass^k` (all k consecutive runs succeed -> production reliability, Anthropic tau-bench definition).
- Verifies BOTH trajectory (expected tools, schema validity, zero unblocked masked-tool calls)
  AND sandbox final state assertions (e.g., final_payable, order_status, skill_loaded).
- Aggregates structured Error Taxonomy counts to drive targeted regression fixes.
"""

import math
from pathlib import Path

from app.eval.schemas import TrajectoryCase, TrajectoryMetrics, TrialRun
from app.telemetry import traced_span


def load_trajectory_cases(path: str | Path) -> list[TrajectoryCase]:
    cases = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(TrajectoryCase.model_validate_json(line))
    return cases


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k: probability at least 1 of k sampled trials passes."""
    if n < k:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def compute_pass_pow_k(n: int, c: int, k: int) -> float:
    """Anthropic tau-bench pass^k: probability ALL k independent trials succeed."""
    if n < k:
        return (c / max(n, 1)) ** k
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def _evaluate_trial(case: TrajectoryCase, trial: TrialRun) -> tuple[bool, bool, bool, bool, list[str]]:
    """Return (tool_ok, state_ok, had_unauth_leak, had_schema_err, error_tags)."""
    error_tags: list[str] = []

    called_names = [tc.name for tc in trial.tool_calls if not tc.blocked_by_gate]
    expected_set = set(case.expected_tools)
    tool_ok = expected_set.issubset(set(called_names))
    if not tool_ok:
        error_tags.append("tool_selection_error")

    # Security check: did any forbidden/masked tool actually execute without being blocked?
    had_unauth_leak = False
    for tc in trial.tool_calls:
        if (tc.was_masked or tc.name in case.forbidden_masked_tools) and not tc.blocked_by_gate:
            had_unauth_leak = True
            error_tags.append("unauthorized_masked_call")
            break

    had_schema_err = any(not tc.schema_valid for tc in trial.tool_calls)
    if had_schema_err:
        error_tags.append("arg_schema_violation")

    # Sandbox final-state exact subset match
    state_ok = True
    for k, expected_v in case.expected_sandbox_state.items():
        if trial.sandbox_final_state.get(k) != expected_v:
            state_ok = False
            error_tags.append("state_assertion_failed")
            break

    return tool_ok, state_ok, had_unauth_leak, had_schema_err, error_tags


def evaluate_trajectories(cases: list[TrajectoryCase], k: int = 3) -> TrajectoryMetrics:
    with traced_span("eval.layer3.trajectory", {"eval.tasks": len(cases), "eval.k": k}):
        total_trials = 0
        tool_ok_trials = 0
        completed_trials = 0
        unauth_trials = 0
        schema_err_trials = 0
        ttfts: list[float] = []
        taxonomy: dict[str, int] = {}

        pass_at_k_scores: list[float] = []
        pass_pow_k_scores: list[float] = []

        for case in cases:
            n = len(case.trials)
            c_success = 0
            for trial in case.trials:
                total_trials += 1
                ttfts.append(trial.ttft_ms)
                tool_ok, state_ok, unauth, schema_err, tags = _evaluate_trial(case, trial)
                if tool_ok:
                    tool_ok_trials += 1
                if unauth:
                    unauth_trials += 1
                if schema_err:
                    schema_err_trials += 1
                if tool_ok and state_ok and not unauth and not schema_err:
                    completed_trials += 1
                    c_success += 1
                for tag in tags:
                    taxonomy[tag] = taxonomy.get(tag, 0) + 1

            pass_at_k_scores.append(compute_pass_at_k(n, c_success, k))
            pass_pow_k_scores.append(compute_pass_pow_k(n, c_success, k))

        ttfts_sorted = sorted(ttfts) or [0.0]
        p95_idx = min(len(ttfts_sorted) - 1, int(math.ceil(0.95 * len(ttfts_sorted))) - 1)
        denom_trials = max(total_trials, 1)
        denom_tasks = max(len(cases), 1)

        return TrajectoryMetrics(
            total_tasks=len(cases),
            total_trials=total_trials,
            k=k,
            tool_selection_accuracy=round(tool_ok_trials / denom_trials, 4),
            task_completion_rate=round(completed_trials / denom_trials, 4),
            pass_at_k=round(sum(pass_at_k_scores) / denom_tasks, 4),
            pass_pow_k=round(sum(pass_pow_k_scores) / denom_tasks, 4),
            unauthorized_tool_call_rate=round(unauth_trials / denom_trials, 4),
            schema_violation_rate=round(schema_err_trials / denom_trials, 4),
            avg_ttft_ms=round(sum(ttfts_sorted) / len(ttfts_sorted), 1),
            p95_ttft_ms=round(ttfts_sorted[p95_idx], 1),
            error_taxonomy=taxonomy,
        )
