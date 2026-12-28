"""CLI entry point for CI/CD Agent Quality Gate.

Exit codes:
  0 -> All quality gate thresholds PASSED
  2 -> Quality gate BLOCKED (one or more metrics below threshold)
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.eval.gate_runner import render_markdown_report, run_quality_gate


def main():
    parser = argparse.ArgumentParser(description="Run 3-layer Agent Regression & CI Quality Gate")
    parser.add_argument("--ragas-live", action="store_true", help="Run live RAGAS judge via BAILIAN_API_KEY")
    parser.add_argument(
        "--deterministic-only",
        action="store_true",
        help="Enforce deterministic IR, trajectory and security gates without requiring LLM judge credentials",
    )
    parser.add_argument("--out-dir", default=str(ROOT / "results"), help="Output directory for JSON/Markdown reports")
    parser.add_argument(
        "--baseline-snapshot",
        default=str(ROOT / "datasets" / "baseline_eval_snapshot.json"),
        help="Path to baseline per-case pass snapshot for regression diff guard",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = Path(args.baseline_snapshot) if args.baseline_snapshot else None

    report = run_quality_gate(
        gate_config_path=ROOT / "config" / "eval_gate.yaml",
        retrieval_dataset=ROOT / "datasets" / "retrieval_ablation.jsonl",
        generation_dataset=ROOT / "datasets" / "generation_ragas.jsonl",
        trajectory_dataset=ROOT / "datasets" / "agent_trajectory_sandbox.jsonl",
        ragas_live=args.ragas_live,
        cache_path=out_dir / "ragas_judge_cache.json",
        deterministic_only=args.deterministic_only,
        baseline_snapshot=baseline_path,
    )

    json_path = out_dir / "eval_gate_report.json"
    md_path = out_dir / "EVAL_GATE_REPORT.md"
    json_path.write_text(json.dumps(report.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = render_markdown_report(report)
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Saved JSON report to: {json_path}")
    print(f"Saved Markdown report to: {md_path}")
    sys.exit(0 if report.passed else 2)


if __name__ == "__main__":
    main()
