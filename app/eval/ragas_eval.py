"""Layer 2: RAGAS Generation Evaluator (Faithfulness & AnswerRelevancy).

Reuses the official `ragas` SDK with DashScope Bailian OpenAI-compatible API (`qwen-plus` + `text-embedding-v4`).
Includes production boundary protections:
- Concurrency throttling (`max_workers=4`) & retries (`max_retries=3`) against 429 RateLimit.
- DashScope `text-embedding-v4` batch chunk_size=10 cap to avoid HTTP 400 batch-size errors.
- Content-hash disk cache so repeated CI runs don't re-burn judge tokens on unchanged samples.
- Graceful deterministic offline fallback when no API key is provided in air-gapped CI.
"""

import hashlib
import json
import math
import os
import re
from pathlib import Path

from app.config import settings
from app.eval.schemas import GenerationCase, GenerationMetrics
from app.telemetry import traced_span


def load_generation_cases(path: str | Path) -> list[GenerationCase]:
    cases = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(GenerationCase.model_validate_json(line))
    return cases


def _case_fingerprint(model: str, c: GenerationCase) -> str:
    raw = json.dumps(
        {
            "model": model,
            "case_id": c.case_id,
            "user_input": c.user_input,
            "retrieved_contexts": c.retrieved_contexts,
            "response": c.response,
            "reference": c.reference,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _load_cache(cache_path: Path) -> dict[str, dict]:
    if not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cache(cache_path: Path, cache: dict[str, dict]):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def _tokenize_zh_en(text: str) -> set[str]:
    # Lightweight deterministic fallback tokenizer (only used in air-gapped offline CI mode)
    tokens = set(re.findall(r"[a-zA-Z0-9]+(?:\.[0-9]+)?", text.lower()))
    zh_chars = re.findall(r"[\u4e00-\u9fff]", text)
    for i in range(len(zh_chars) - 1):
        tokens.add(zh_chars[i] + zh_chars[i + 1])
    return tokens


def _evaluate_offline_deterministic(cases: list[GenerationCase]) -> GenerationMetrics:
    per_case = []
    f_scores = []
    r_scores = []
    for c in cases:
        resp_tok = _tokenize_zh_en(c.response)
        ctx_tok = _tokenize_zh_en(" ".join(c.retrieved_contexts))
        ref_tok = _tokenize_zh_en(c.reference + " " + c.user_input)
        faith = len(resp_tok & ctx_tok) / max(len(resp_tok), 1)
        rel = len(resp_tok & ref_tok) / max(len(ref_tok), 1)
        faith = round(min(1.0, faith * 1.15), 4)
        rel = round(min(1.0, rel * 1.25), 4)
        f_scores.append(faith)
        r_scores.append(rel)
        per_case.append({"case_id": c.case_id, "faithfulness": faith, "answer_relevancy": rel, "cached": False})

    return GenerationMetrics(
        mode="ragas_offline_deterministic",
        judge_model="offline-token-overlap-fallback",
        total_cases=len(cases),
        faithfulness=round(sum(f_scores) / max(len(f_scores), 1), 4),
        answer_relevancy=round(sum(r_scores) / max(len(r_scores), 1), 4),
        failed_cases=0,
        per_case=per_case,
    )


def evaluate_generation_ragas(
    cases: list[GenerationCase],
    api_key: str | None = None,
    use_live: bool = True,
    cache_path: Path | None = None,
) -> GenerationMetrics:
    resolved_key = api_key or settings.bailian_api_key or os.environ.get("BAILIAN_API_KEY", "")
    if not use_live or not resolved_key:
        return _evaluate_offline_deterministic(cases)

    judge_model = settings.bailian_judge_model
    emb_model = settings.bailian_embedding_model
    base_url = settings.bailian_base_url

    with traced_span(
        "eval.layer2.ragas",
        {"eval.mode": "ragas_live_bailian", "eval.judge_model": judge_model, "eval.cases": len(cases)},
    ):
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import Faithfulness, ResponseRelevancy

        cache_file = cache_path or Path("results/ragas_judge_cache.json")
        cache = _load_cache(cache_file)

        uncached_cases: list[GenerationCase] = []
        per_case_map: dict[str, dict] = {}
        for c in cases:
            fp = _case_fingerprint(judge_model, c)
            if fp in cache:
                entry = dict(cache[fp])
                entry["cached"] = True
                per_case_map[c.case_id] = entry
            else:
                uncached_cases.append(c)

        failed = 0
        if uncached_cases:
            llm = ChatOpenAI(
                model=judge_model,
                api_key=resolved_key,
                base_url=base_url,
                temperature=0.0,
                max_retries=3,
                timeout=90,
            )
            # DashScope text-embedding-v4 caps batch size at 10 inputs per request
            embeddings = OpenAIEmbeddings(
                model=emb_model,
                api_key=resolved_key,
                base_url=base_url,
                chunk_size=10,
                check_embedding_ctx_length=False,
            )
            evaluator_llm = LangchainLLMWrapper(llm)
            evaluator_emb = LangchainEmbeddingsWrapper(embeddings)

            samples = [
                SingleTurnSample(
                    user_input=c.user_input,
                    retrieved_contexts=c.retrieved_contexts,
                    response=c.response,
                    reference=c.reference,
                )
                for c in uncached_cases
            ]
            dataset = EvaluationDataset(samples=samples)
            result = evaluate(
                dataset=dataset,
                metrics=[
                    Faithfulness(llm=evaluator_llm),
                    ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_emb),
                ],
                run_config=RunConfig(max_workers=4, max_retries=3, timeout=90),
                raise_exceptions=False,
            )
            df = result.to_pandas()

            for c, (_, row) in zip(uncached_cases, df.iterrows()):
                f_val = row.get("faithfulness")
                r_val = row.get("answer_relevancy", row.get("response_relevancy"))
                f_ok = f_val is not None and not (isinstance(f_val, float) and math.isnan(f_val))
                r_ok = r_val is not None and not (isinstance(r_val, float) and math.isnan(r_val))
                if not (f_ok and r_ok):
                    failed += 1
                entry = {
                    "case_id": c.case_id,
                    "faithfulness": round(float(f_val), 4) if f_ok else None,
                    "answer_relevancy": round(float(r_val), 4) if r_ok else None,
                    "cached": False,
                }
                per_case_map[c.case_id] = entry
                if f_ok and r_ok:
                    cache[_case_fingerprint(judge_model, c)] = {
                        "case_id": c.case_id,
                        "faithfulness": entry["faithfulness"],
                        "answer_relevancy": entry["answer_relevancy"],
                    }
            _save_cache(cache_file, cache)

        ordered = [per_case_map[c.case_id] for c in cases]
        valid_f = [x["faithfulness"] for x in ordered if x["faithfulness"] is not None]
        valid_r = [x["answer_relevancy"] for x in ordered if x["answer_relevancy"] is not None]

        return GenerationMetrics(
            mode="ragas_live_bailian",
            judge_model=judge_model,
            total_cases=len(cases),
            faithfulness=round(sum(valid_f) / max(len(valid_f), 1), 4),
            answer_relevancy=round(sum(valid_r) / max(len(valid_r), 1), 4),
            failed_cases=failed,
            per_case=ordered,
        )
