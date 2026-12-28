"""Layer 3: τ-bench Style Trajectory, Sandbox State Assertion, Cost Accounting & Badcase Attribution.

- Separates `pass@k` (capability upper bound) from `pass^k` (production reliability across k runs).
- Verifies tool routing, argument schema validity, masked-tool guardrails, and sandbox final state.
- Computes per-trial step count, token usage, CNY cost, per-case pass map, and structured badcase attribution.
"""

import math
from pathlib import Path

from app.eval.schemas import BadCaseRecord, TrajectoryCase, TrajectoryMetrics, TrialRun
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


def _diagnose_badcase(
    case: TrajectoryCase,
    trial: TrialRun,
    called_names: list[str],
    error_tags: list[str],
) -> BadCaseRecord:
    missing_tools = [t for t in case.expected_tools if t not in set(called_names)]
    state_diffs = [
        f"{k}: 期望 {expected_v}, 实得 {trial.sandbox_final_state.get(k)}"
        for k, expected_v in case.expected_sandbox_state.items()
        if trial.sandbox_final_state.get(k) != expected_v
    ]

    if "unauthorized_masked_call" in error_tags:
        category = "guardrail_bypass"
        detail = f"未拦截遮蔽工具调用: {called_names}"
    elif "arg_schema_violation" in error_tags:
        category = "arg_schema_violation"
        detail = "工具入参未通过 Schema 校验"
    elif missing_tools:
        category = "tool_routing_omission"
        parts = [f"漏调工具 {missing_tools}"]
        if state_diffs:
            parts.append("终态偏移(" + "; ".join(state_diffs) + ")")
        detail = "；".join(parts)
    else:
        category = "sandbox_state_drift"
        detail = "; ".join(state_diffs) if state_diffs else "终态断言不匹配"

    return BadCaseRecord(
        case_id=case.case_id,
        scene=case.scene,
        trial_index=trial.trial_index,
        expected_tools=list(case.expected_tools),
        actual_tools=called_names,
        expected_state=dict(case.expected_sandbox_state),
        actual_state=dict(trial.sandbox_final_state),
        error_tags=list(error_tags),
        root_cause_category=category,
        root_cause_detail=detail,
    )


def _evaluate_trial(
    case: TrajectoryCase, trial: TrialRun
) -> tuple[bool, bool, bool, bool, list[str], list[str]]:
    """Return (tool_ok, state_ok, had_unauth_leak, had_schema_err, error_tags, called_names)."""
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
    for key, expected_v in case.expected_sandbox_state.items():
        if trial.sandbox_final_state.get(key) != expected_v:
            state_ok = False
            error_tags.append("state_assertion_failed")
            break

    return tool_ok, state_ok, had_unauth_leak, had_schema_err, error_tags, called_names


def evaluate_trajectories(
    cases: list[TrajectoryCase],
    k: int = 3,
    input_price_per_1k: float = 0.0008,
    output_price_per_1k: float = 0.0020,
) -> TrajectoryMetrics:
    with traced_span("eval.layer3.trajectory", {"eval.tasks": len(cases), "eval.k": k}):
        total_trials = 0
        tool_ok_trials = 0
        completed_trials = 0
        unauth_trials = 0
        schema_err_trials = 0
        ttfts: list[float] = []
        steps_list: list[int] = []
        tokens_list: list[int] = []
        costs_list: list[float] = []
        taxonomy: dict[str, int] = {}
        per_case_pass: dict[str, bool] = {}
        bad_cases: list[BadCaseRecord] = []

        pass_at_k_scores: list[float] = []
        pass_pow_k_scores: list[float] = []

        for case in cases:
            n = len(case.trials)
            c_success = 0
            for trial in case.trials:
                total_trials += 1
                ttfts.append(trial.ttft_ms)
                steps = max(trial.step_count, len(trial.tool_calls), 1)
                steps_list.append(steps)
                total_tok = trial.prompt_tokens + trial.completion_tokens
                tokens_list.append(total_tok)
                trial_cost = (
                    (trial.prompt_tokens / 1000.0) * input_price_per_1k
                    + (trial.completion_tokens / 1000.0) * output_price_per_1k
                )
                costs_list.append(trial_cost)

                tool_ok, state_ok, unauth, schema_err, tags, called_names = _evaluate_trial(case, trial)
                if tool_ok:
                    tool_ok_trials += 1
                if unauth:
                    unauth_trials += 1
                if schema_err:
                    schema_err_trials += 1
                if tool_ok and state_ok and not unauth and not schema_err:
                    completed_trials += 1
                    c_success += 1
                else:
                    bad_cases.append(_diagnose_badcase(case, trial, called_names, tags))
                for tag in tags:
                    taxonomy[tag] = taxonomy.get(tag, 0) + 1

            per_case_pass[case.case_id] = (c_success == n and n > 0)
            pass_at_k_scores.append(compute_pass_at_k(n, c_success, k))
            pass_pow_k_scores.append(compute_pass_pow_k(n, c_success, k))

        ttfts_sorted = sorted(ttfts) or [0.0]
        p95_idx = min(len(ttfts_sorted) - 1, int(math.ceil(0.95 * len(ttfts_sorted))) - 1)
        costs_sorted = sorted(costs_list) or [0.0]
        p95_cost_idx = min(len(costs_sorted) - 1, int(math.ceil(0.95 * len(costs_sorted))) - 1)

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
            avg_steps_per_trial=round(sum(steps_list) / denom_trials, 2),
            avg_tokens_per_trial=round(sum(tokens_list) / denom_trials, 1),
            avg_cost_cny_per_trial=round(sum(costs_sorted) / denom_trials, 5),
            p95_cost_cny_per_trial=round(costs_sorted[p95_cost_idx], 5),
            error_taxonomy=taxonomy,
            per_case_pass=per_case_pass,
            bad_cases=bad_cases,
        )
