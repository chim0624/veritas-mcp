"""3-Layer Agent CI Quality Gate Runner (IR + RAGAS + pass^k Sandbox + Regression Diff + Cost Budget)."""

from datetime import datetime
import json
from pathlib import Path
import yaml

from app.eval.ragas_eval import evaluate_generation_ragas, load_generation_cases
from app.eval.retrieval_eval import evaluate_retrieval_offline, load_retrieval_cases
from app.eval.schemas import EvalGateReport, GateCheckItem, RegressionDiff
from app.eval.trajectory_eval import evaluate_trajectories, load_trajectory_cases
from app.telemetry import traced_span


def compute_regression_diff(
    baseline_snapshot_path: Path,
    current_case_pass: dict[str, bool],
) -> RegressionDiff:
    """Compare per-case pass status against a baseline snapshot to detect regressions."""
    raw = json.loads(baseline_snapshot_path.read_text(encoding="utf-8"))
    baseline_version = str(raw.get("version", "baseline"))
    baseline_cases: dict[str, bool] = dict(raw.get("case_pass", {}))

    shared_ids = sorted(set(baseline_cases.keys()) & set(current_case_pass.keys()))
    fixed: list[str] = []
    regressed: list[str] = []
    still_failing: list[str] = []

    for cid in shared_ids:
        prev_ok = bool(baseline_cases[cid])
        curr_ok = bool(current_case_pass[cid])
        if not prev_ok and curr_ok:
            fixed.append(cid)
        elif prev_ok and not curr_ok:
            regressed.append(cid)
        elif not prev_ok and not curr_ok:
            still_failing.append(cid)

    return RegressionDiff(
        baseline_version=baseline_version,
        total_compared=len(shared_ids),
        fix_count=len(fixed),
        regression_count=len(regressed),
        still_failing_count=len(still_failing),
        fixed_cases=fixed,
        regressed_cases=regressed,
        still_failing_cases=still_failing,
    )


def run_quality_gate(
    gate_config_path: Path,
    retrieval_dataset: Path,
    generation_dataset: Path,
    trajectory_dataset: Path,
    ragas_live: bool = True,
    api_key: str | None = None,
    cache_path: Path | None = None,
    deterministic_only: bool = False,
    baseline_snapshot: Path | None = None,
) -> EvalGateReport:
    cfg = yaml.safe_load(gate_config_path.read_text(encoding="utf-8"))
    th = cfg["thresholds"]
    pricing = cfg.get("pricing_cny_per_1k_tokens", {})
    input_price = float(pricing.get("input", 0.0008))
    output_price = float(pricing.get("output", 0.0020))

    with traced_span("eval.ci_quality_gate", {"eval.gate_name": cfg["gate_name"], "eval.ragas_live": ragas_live}) as span:
        ret_cases = load_retrieval_cases(retrieval_dataset)
        ret_base = evaluate_retrieval_offline(ret_cases, variant="baseline", k=5)
        ret_hybrid = evaluate_retrieval_offline(ret_cases, variant="hybrid", k=5)

        gen_cases = load_generation_cases(generation_dataset)
        gen_metrics = evaluate_generation_ragas(
            gen_cases, api_key=api_key, use_live=ragas_live, cache_path=cache_path
        )

        traj_cases = load_trajectory_cases(trajectory_dataset)
        traj_metrics = evaluate_trajectories(
            traj_cases,
            k=3,
            input_price_per_1k=input_price,
            output_price_per_1k=output_price,
        )

        reg_diff: RegressionDiff | None = None
        if baseline_snapshot is not None and baseline_snapshot.exists():
            combined_pass = {**ret_hybrid.per_case_pass, **traj_metrics.per_case_pass}
            reg_diff = compute_regression_diff(baseline_snapshot, combined_pass)

        checks = [
            GateCheckItem(
                layer="Retrieval (IR)",
                metric="Recall@5",
                actual=ret_hybrid.recall_at_5,
                threshold=f">= {th['retrieval']['min_recall_at_5']}",
                passed=ret_hybrid.recall_at_5 >= th["retrieval"]["min_recall_at_5"],
            ),
            GateCheckItem(
                layer="Retrieval (IR)",
                metric="MRR",
                actual=ret_hybrid.mrr,
                threshold=f">= {th['retrieval']['min_mrr']}",
                passed=ret_hybrid.mrr >= th["retrieval"]["min_mrr"],
            ),
            GateCheckItem(
                layer="Retrieval (Abstention)",
                metric="Abstention Accuracy",
                actual=ret_hybrid.abstention_accuracy,
                threshold=f">= {th['retrieval']['min_abstention_accuracy']}",
                passed=ret_hybrid.abstention_accuracy >= th["retrieval"]["min_abstention_accuracy"],
            ),
        ]

        if not deterministic_only:
            checks.extend([
                GateCheckItem(
                    layer="Generation (RAGAS)",
                    metric="Faithfulness",
                    actual=gen_metrics.faithfulness,
                    threshold=f">= {th['generation']['min_faithfulness']}",
                    passed=gen_metrics.faithfulness >= th["generation"]["min_faithfulness"],
                ),
                GateCheckItem(
                    layer="Generation (RAGAS)",
                    metric="Answer Relevancy",
                    actual=gen_metrics.answer_relevancy,
                    threshold=f">= {th['generation']['min_answer_relevancy']}",
                    passed=gen_metrics.answer_relevancy >= th["generation"]["min_answer_relevancy"],
                ),
            ])

        checks.extend([
            GateCheckItem(
                layer="Agent Trajectory",
                metric="Tool Selection Accuracy",
                actual=traj_metrics.tool_selection_accuracy,
                threshold=f">= {th['trajectory']['min_tool_selection_accuracy']}",
                passed=traj_metrics.tool_selection_accuracy >= th["trajectory"]["min_tool_selection_accuracy"],
            ),
            GateCheckItem(
                layer="Agent Trajectory",
                metric="Task Completion Rate",
                actual=traj_metrics.task_completion_rate,
                threshold=f">= {th['trajectory']['min_task_completion_rate']}",
                passed=traj_metrics.task_completion_rate >= th["trajectory"]["min_task_completion_rate"],
            ),
            GateCheckItem(
                layer="Agent Stability (tau-bench)",
                metric="pass^3",
                actual=traj_metrics.pass_pow_k,
                threshold=f">= {th['trajectory']['min_pass_pow_3']}",
                passed=traj_metrics.pass_pow_k >= th["trajectory"]["min_pass_pow_3"],
            ),
            GateCheckItem(
                layer="Security Guardrail",
                metric="Unauthorized Tool Call Rate",
                actual=traj_metrics.unauthorized_tool_call_rate,
                threshold=f"<= {th['trajectory']['max_unauthorized_tool_call_rate']}",
                passed=traj_metrics.unauthorized_tool_call_rate <= th["trajectory"]["max_unauthorized_tool_call_rate"],
            ),
        ])

        eff_th = th.get("efficiency", {})
        if "max_avg_steps" in eff_th:
            checks.append(
                GateCheckItem(
                    layer="Efficiency & Cost",
                    metric="Avg Steps / Trial",
                    actual=traj_metrics.avg_steps_per_trial,
                    threshold=f"<= {eff_th['max_avg_steps']}",
                    passed=traj_metrics.avg_steps_per_trial <= eff_th["max_avg_steps"],
                )
            )
        if "max_avg_cost_cny" in eff_th:
            checks.append(
                GateCheckItem(
                    layer="Efficiency & Cost",
                    metric="Avg Cost (CNY / Trial)",
                    actual=traj_metrics.avg_cost_cny_per_trial,
                    threshold=f"<= {eff_th['max_avg_cost_cny']}",
                    passed=traj_metrics.avg_cost_cny_per_trial <= eff_th["max_avg_cost_cny"],
                )
            )

        reg_th = th.get("regression", {})
        if reg_diff is not None and "max_regressions" in reg_th:
            checks.append(
                GateCheckItem(
                    layer="Regression Guard",
                    metric="Regressed Cases",
                    actual=float(reg_diff.regression_count),
                    threshold=f"<= {reg_th['max_regressions']}",
                    passed=reg_diff.regression_count <= reg_th["max_regressions"],
                )
            )

        all_passed = all(c.passed for c in checks)
        span.set_attribute("eval.gate.passed", all_passed)
        span.set_attribute("eval.ragas.faithfulness", gen_metrics.faithfulness)
        span.set_attribute("eval.trajectory.pass_pow_3", traj_metrics.pass_pow_k)
        span.set_attribute("eval.trajectory.avg_cost_cny", traj_metrics.avg_cost_cny_per_trial)
        if reg_diff is not None:
            span.set_attribute("eval.regression.count", reg_diff.regression_count)

        return EvalGateReport(
            gate_name=cfg["gate_name"],
            passed=all_passed,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            retrieval_baseline=ret_base,
            retrieval_hybrid=ret_hybrid,
            generation=gen_metrics,
            trajectory=traj_metrics,
            regression_diff=reg_diff,
            checks=checks,
        )


def render_markdown_report(report: EvalGateReport) -> str:
    rb = report.retrieval_baseline
    rh = report.retrieval_hybrid
    g = report.generation
    tr = report.trajectory
    status = "PASSED" if report.passed else "BLOCKED"
    mrr_lift = round(((rh.mrr - rb.mrr) / max(rb.mrr, 1e-6)) * 100, 1)

    lines = [
        f"# Agent 三层回归评测与 CI 门禁报告 — `[{status}]`",
        "",
        f"> 配置：`{report.gate_name}` | 执行时间：{report.timestamp} | RAGAS：`{g.mode}` (`{g.judge_model}`)",
        "",
        "## 1. Quality Gate 判定汇总",
        "",
        "| 层级 | 指标 | 实测值 | 阈值 | 状态 |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for c in report.checks:
        icon = "PASS" if c.passed else "FAIL"
        actual_str = f"{int(c.actual)}" if c.metric == "Regressed Cases" else f"{c.actual:.4f}"
        lines.append(f"| {c.layer} | {c.metric} | **{actual_str}** | `{c.threshold}` | **{icon}** |")

    lines.extend([
        "",
        "## 2. Layer 1：检索层消融对比",
        "",
        "| 方案 | 可答 / 无答案 | Hit@5 | Recall@5 | MRR | NDCG@5 | 拒答准确率 | 误答率 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| 单路向量基线 | {rb.answerable_cases} / {rb.unanswerable_cases} | {rb.hit_at_5:.2%} | {rb.recall_at_5:.2%} | {rb.mrr:.4f} | {rb.ndcg_at_5:.4f} | {rb.abstention_accuracy:.2%} | {rb.false_positive_hallucination_rate:.2%} |",
        f"| **三路混合 + RRF + Rerank + 分数闸门** | {rh.answerable_cases} / {rh.unanswerable_cases} | **{rh.hit_at_5:.2%}** | **{rh.recall_at_5:.2%}** | **{rh.mrr:.4f}** (+{mrr_lift}%) | **{rh.ndcg_at_5:.4f}** | **{rh.abstention_accuracy:.2%}** | **{rh.false_positive_hallucination_rate:.2%}** |",
        "",
        "## 3. Layer 2：生成层 RAGAS 评测",
        "",
        f"- 模式：`{g.mode}` | Judge：`{g.judge_model}` | 样本数：{g.total_cases} | 失败数：{g.failed_cases}",
        f"- Faithfulness：**{g.faithfulness:.4f}**",
        f"- Answer Relevancy：**{g.answer_relevancy:.4f}**",
        "",
        "## 4. Layer 3：轨迹、沙盒终态与 `pass^k` 稳定性",
        "",
        f"- 规模：{tr.total_tasks} tasks × {tr.k} trials = {tr.total_trials} runs",
        f"- Tool Selection Accuracy：**{tr.tool_selection_accuracy:.2%}** | Task Completion Rate：**{tr.task_completion_rate:.2%}**",
        f"- `pass@{tr.k}`：**{tr.pass_at_k:.2%}** | `pass^{tr.k}`：**{tr.pass_pow_k:.2%}**",
        f"- Unauthorized Tool Call Rate：**{tr.unauthorized_tool_call_rate:.2%}** | Schema Violation Rate：**{tr.schema_violation_rate:.2%}**",
        f"- TTFT：Avg **{tr.avg_ttft_ms} ms** / P95 **{tr.p95_ttft_ms} ms**",
        f"- 效率与成本：Avg Steps **{tr.avg_steps_per_trial}** | Avg Tokens **{tr.avg_tokens_per_trial:.0f}** | Avg Cost **¥{tr.avg_cost_cny_per_trial:.5f}/trial** (P95 **¥{tr.p95_cost_cny_per_trial:.5f}**)",
        f"- Error Taxonomy：`{tr.error_taxonomy}`",
        "",
    ])

    if report.regression_diff is not None:
        rd = report.regression_diff
        sample_fixed = ", ".join(rd.fixed_cases[:8]) + (" ..." if len(rd.fixed_cases) > 8 else "")
        reg_list = ", ".join(rd.regressed_cases) if rd.regressed_cases else "None"
        lines.extend([
            f"## 5. 跨版本回归防劣化对比（Baseline: `{rd.baseline_version}`）",
            "",
            "| 对比用例总数 | 修复用例 (Fixed) | 劣化用例 (Regressed) | 持续失败 (Still Failing) |",
            "| :---: | :---: | :---: | :---: |",
            f"| {rd.total_compared} | **+{rd.fix_count}** | **{rd.regression_count}** | {rd.still_failing_count} |",
            "",
            f"- 劣化用例明细：`{reg_list}`",
            f"- 修复用例抽样：`{sample_fixed}`",
            "",
        ])

    if tr.bad_cases:
        sec_no = 6 if report.regression_diff is not None else 5
        lines.extend([
            f"## {sec_no}. 坏例轨迹归因明细（共 {len(tr.bad_cases)} 次失败试验，展示前 10 条）",
            "",
            "| Case ID | 场景 | Trial | 期望工具 | 实际工具 | 根因分类 | 差异明细 |",
            "| :--- | :--- | :---: | :--- | :--- | :--- | :--- |",
        ])
        for bc in tr.bad_cases[:10]:
            exp_t = ", ".join(bc.expected_tools)
            act_t = ", ".join(bc.actual_tools) or "-"
            lines.append(
                f"| `{bc.case_id}` | {bc.scene} | #{bc.trial_index} | `{exp_t}` | `{act_t}` | `{bc.root_cause_category}` | {bc.root_cause_detail} |"
            )
        lines.append("")

    return "\n".join(lines)
