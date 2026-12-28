"""Layer 1: Bucketed Retrieval IR Evaluator (Hit@K, Recall@K, MRR, NDCG@K + Abstention).

Strictly separates answerable vs unanswerable (abstention) buckets so unanswerable queries
never pollute Recall@K / MRR denominators. Also supports live HTTP calls to `/rag/eval`.
"""

import json
import math
from pathlib import Path
from typing import Literal

import httpx

from app.eval.schemas import RetrievalCase, RetrievalMetrics
from app.telemetry import traced_span


def load_retrieval_cases(path: str | Path) -> list[RetrievalCase]:
    cases = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(RetrievalCase.model_validate_json(line))
    return cases


def _ndcg_at_k(retrieved: list[str], relevant: set[str], k: int = 5) -> float:
    if not relevant:
        return 0.0
    dcg = 0.0
    for idx, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval_offline(
    cases: list[RetrievalCase],
    variant: Literal["baseline", "hybrid"] = "hybrid",
    k: int = 5,
) -> RetrievalMetrics:
    with traced_span("eval.layer1.retrieval", {"eval.variant": variant, "eval.cases": len(cases)}):
        answerable = [c for c in cases if c.answerable]
        unanswerable = [c for c in cases if not c.answerable]

        hit_sum = 0.0
        recall_sum = 0.0
        mrr_sum = 0.0
        ndcg_sum = 0.0
        per_case_pass: dict[str, bool] = {}

        for c in answerable:
            retrieved = c.hybrid_retrieved_doc_ids if variant == "hybrid" else c.baseline_retrieved_doc_ids
            top_k = retrieved[:k]
            rel = set(c.reference_doc_ids)
            if not rel:
                per_case_pass[c.case_id] = True
                continue
            matched = [d for d in top_k if d in rel]
            if matched:
                hit_sum += 1.0
            per_case_pass[c.case_id] = bool(matched)
            recall_sum += len(set(matched)) / len(rel)
            first_rank = next((idx for idx, d in enumerate(top_k, start=1) if d in rel), None)
            if first_rank is not None:
                mrr_sum += 1.0 / first_rank
            ndcg_sum += _ndcg_at_k(top_k, rel, k=k)

        abstain_correct = 0
        for c in unanswerable:
            abstained = c.hybrid_abstained if variant == "hybrid" else c.baseline_abstained
            per_case_pass[c.case_id] = bool(abstained)
            if abstained:
                abstain_correct += 1

        n_ans = max(len(answerable), 1)
        n_unans = max(len(unanswerable), 1)
        abstention_acc = abstain_correct / n_unans if unanswerable else 1.0
        fp_hallucination = 1.0 - abstention_acc if unanswerable else 0.0

        return RetrievalMetrics(
            label=f"retrieval_{variant}",
            total_cases=len(cases),
            answerable_cases=len(answerable),
            unanswerable_cases=len(unanswerable),
            hit_at_5=round(hit_sum / n_ans, 4),
            recall_at_5=round(recall_sum / n_ans, 4),
            mrr=round(mrr_sum / n_ans, 4),
            ndcg_at_5=round(ndcg_sum / n_ans, 4),
            abstention_accuracy=round(abstention_acc, 4),
            false_positive_hallucination_rate=round(fp_hallucination, 4),
            per_case_pass=per_case_pass,
        )


async def evaluate_retrieval_live_endpoint(
    cases: list[RetrievalCase],
    service_base_url: str,
    k: int = 5,
    timeout_sec: float = 30.0,
) -> RetrievalMetrics:
    """Query live upstream `GET /rag/eval?question=...` asynchronously and score IR + Abstention."""
    url = f"{service_base_url.rstrip('/')}/rag/eval"
    live_cases: list[RetrievalCase] = []
    async with httpx.AsyncClient(timeout=timeout_sec) as client:
        for c in cases:
            resp = await client.get(url, params={"question": c.question})
            resp.raise_for_status()
            payload = resp.json().get("data") or {}
            docs = payload.get("retrievedDocIds") or []
            has_kb = bool(payload.get("hasKb", len(docs) > 0))
            cloned = c.model_copy(
                update={
                    "hybrid_retrieved_doc_ids": docs,
                    "hybrid_abstained": (not has_kb) or (len(docs) == 0),
                }
            )
            live_cases.append(cloned)
    metrics = evaluate_retrieval_offline(live_cases, variant="hybrid", k=k)
    metrics.label = "retrieval_live_endpoint"
    return metrics
