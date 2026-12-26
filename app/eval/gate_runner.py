"""3-Layer Agent CI Quality Gate Runner (IR + RAGAS + pass^k Sandbox)."""

from datetime import datetime
from pathlib import Path
import yaml

from app.eval.ragas_eval import evaluate_generation_ragas, load_generation_cases
from app.eval.retrieval_eval import evaluate_retrieval_offline, load_retrieval_cases
from app.eval.schemas import EvalGateReport, GateCheckItem
from app.eval.trajectory_eval import evaluate_trajectories, load_trajectory_cases
from app.telemetry import traced_span


def run_quality_gate(
    gate_config_path: Path,
    retrieval_dataset: Path,
    generation_dataset: Path,
    trajectory_dataset: Path,
    ragas_live: bool = True,
    api_key: str | None = None,
    cache_path: Path | None = None,
    deterministic_only: bool = False,
) -> EvalGateReport:
    cfg = yaml.safe_load(gate_config_path.read_text(encoding="utf-8"))
    th = cfg["thresholds"]

    with traced_span("eval.ci_quality_gate", {"eval.gate_name": cfg["gate_name"], "eval.ragas_live": ragas_live}) as span:
        ret_cases = load_retrieval_cases(retrieval_dataset)
        ret_base = evaluate_retrieval_offline(ret_cases, variant="baseline", k=5)
        ret_hybrid = evaluate_retrieval_offline(ret_cases, variant="hybrid", k=5)

        gen_cases = load_generation_cases(generation_dataset)
        gen_metrics = evaluate_generation_ragas(
            gen_cases, api_key=api_key, use_live=ragas_live, cache_path=cache_path
        )

        traj_cases = load_trajectory_cases(trajectory_dataset)
        traj_metrics = evaluate_trajectories(traj_cases, k=3)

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

        all_passed = all(c.passed for c in checks)
        span.set_attribute("eval.gate.passed", all_passed)
        span.set_attribute("eval.ragas.faithfulness", gen_metrics.faithfulness)
        span.set_attribute("eval.trajectory.pass_pow_3", traj_metrics.pass_pow_k)

        return EvalGateReport(
            gate_name=cfg["gate_name"],
            passed=all_passed,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            retrieval_baseline=ret_base,
            retrieval_hybrid=ret_hybrid,
            generation=gen_metrics,
            trajectory=traj_metrics,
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
        lines.append(f"| {c.layer} | {c.metric} | **{c.actual:.4f}** | `{c.threshold}` | **{icon}** |")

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
        f"- Error Taxonomy：`{tr.error_taxonomy}`",
        "",
    ])
    return "\n".join(lines)
