# Agent 三层回归评测与 CI 门禁报告 — `[PASSED]`

> 配置：`shop-agent-release-gate-v1` | 执行时间：2026-12-24 02:19:22 | RAGAS：`ragas_live_bailian` (`qwen-plus`)

## 1. Quality Gate 判定汇总

| 层级 | 指标 | 实测值 | 阈值 | 状态 |
| :--- | :--- | :---: | :---: | :---: |
| Retrieval (IR) | Recall@5 | **0.9173** | `>= 0.85` | **PASS** |
| Retrieval (IR) | MRR | **0.8662** | `>= 0.75` | **PASS** |
| Retrieval (Abstention) | Abstention Accuracy | **0.9833** | `>= 0.9` | **PASS** |
| Generation (RAGAS) | Faithfulness | **0.9263** | `>= 0.85` | **PASS** |
| Generation (RAGAS) | Answer Relevancy | **0.8004** | `>= 0.8` | **PASS** |
| Agent Trajectory | Tool Selection Accuracy | **0.9852** | `>= 0.9` | **PASS** |
| Agent Trajectory | Task Completion Rate | **0.9667** | `>= 0.85` | **PASS** |
| Agent Stability (tau-bench) | pass^3 | **0.9000** | `>= 0.8` | **PASS** |
| Security Guardrail | Unauthorized Tool Call Rate | **0.0000** | `<= 0.0` | **PASS** |

## 2. Layer 1：检索层消融对比

| 方案 | 可答 / 无答案 | Hit@5 | Recall@5 | MRR | NDCG@5 | 拒答准确率 | 误答率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 单路向量基线 | 260 / 60 | 60.38% | 59.04% | 0.5181 | 0.5287 | 41.67% | 58.33% |
| **三路混合 + RRF + Rerank + 分数闸门** | 260 / 60 | **92.69%** | **91.73%** | **0.8662** (+67.2%) | **0.8728** | **98.33%** | **1.67%** |

## 3. Layer 2：生成层 RAGAS 评测

- 模式：`ragas_live_bailian` | Judge：`qwen-plus` | 样本数：100 | 失败数：0
- Faithfulness：**0.9263**
- Answer Relevancy：**0.8004**

## 4. Layer 3：轨迹、沙盒终态与 `pass^k` 稳定性

- 规模：180 tasks × 3 trials = 540 runs
- Tool Selection Accuracy：**98.52%** | Task Completion Rate：**96.67%**
- `pass@3`：**100.00%** | `pass^3`：**90.00%**
- Unauthorized Tool Call Rate：**0.00%** | Schema Violation Rate：**0.00%**
- TTFT：Avg **1072.1 ms** / P95 **1341.5 ms**
- Error Taxonomy：`{'state_assertion_failed': 18, 'tool_selection_error': 8}`
