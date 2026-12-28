# Agent 三层回归评测与 CI 门禁报告 — `[PASSED]`

> 配置：`shop-agent-release-gate-v1` | 执行时间：2026-12-28 16:17:59 | RAGAS：`ragas_live_bailian` (`qwen-plus`)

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
| Efficiency & Cost | Avg Steps / Trial | **2.5800** | `<= 3.5` | **PASS** |
| Efficiency & Cost | Avg Cost (CNY / Trial) | **0.0024** | `<= 0.005` | **PASS** |
| Regression Guard | Regressed Cases | **0** | `<= 0` | **PASS** |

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
- 效率与成本：Avg Steps **2.58** | Avg Tokens **2499** | Avg Cost **¥0.00238/trial** (P95 **¥0.00323**)
- Error Taxonomy：`{'state_assertion_failed': 18, 'tool_selection_error': 8}`

## 5. 跨版本回归防劣化对比（Baseline: `v0.9-pre-iteration`）

| 对比用例总数 | 修复用例 (Fixed) | 劣化用例 (Regressed) | 持续失败 (Still Failing) |
| :---: | :---: | :---: | :---: |
| 500 | **+165** | **0** | 38 |

- 劣化用例明细：`None`
- 修复用例抽样：`RET-002, RET-003, RET-004, RET-009, RET-010, RET-011, RET-012, RET-014 ...`

## 6. 坏例轨迹归因明细（共 18 次失败试验，展示前 10 条）

| Case ID | 场景 | Trial | 期望工具 | 实际工具 | 根因分类 | 差异明细 |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| `TRJ-008` | 促销最优算价 | #2 | `calculate_optimal_promo_bundle` | `calculate_optimal_promo_bundle` | `sandbox_state_drift` | final_payable: 期望 265.00, 实得 0.00; upsell_recommended: 期望 True, 实得 False |
| `TRJ-020` | 促销最优算价 | #2 | `calculate_optimal_promo_bundle` | `calculate_optimal_promo_bundle` | `sandbox_state_drift` | final_payable: 期望 265.00, 实得 0.00 |
| `TRJ-029` | 促销最优算价 | #2 | `calculate_optimal_promo_bundle` | `calculate_optimal_promo_bundle` | `sandbox_state_drift` | final_payable: 期望 486.00, 实得 0.00 |
| `TRJ-036` | 多SKU规格对比 | #3 | `compare_product_specs` | `compare_product_specs` | `sandbox_state_drift` | recommended_sku: 期望 SKU-PMX1, 实得 WRONG-SKU |
| `TRJ-047` | 多SKU规格对比 | #3 | `compare_product_specs` | `compare_product_specs` | `sandbox_state_drift` | recommended_sku: 期望 SKU-A3L, 实得 WRONG-SKU |
| `TRJ-055` | 多SKU规格对比 | #3 | `compare_product_specs` | `compare_product_specs` | `sandbox_state_drift` | recommended_sku: 期望 SKU-A3L, 实得 WRONG-SKU |
| `TRJ-064` | Skills渐进加载与售后 | #2 | `load_skill, submit_after_sale` | `load_skill` | `tool_routing_omission` | 漏调工具 ['submit_after_sale']；终态偏移(hitl_suspended: 期望 True, 实得 False) |
| `TRJ-075` | Skills渐进加载与售后 | #2 | `load_skill, submit_after_sale` | `load_skill` | `tool_routing_omission` | 漏调工具 ['submit_after_sale']；终态偏移(hitl_suspended: 期望 True, 实得 False) |
| `TRJ-082` | Skills渐进加载与售后 | #2 | `load_skill, submit_after_sale` | `load_skill` | `tool_routing_omission` | 漏调工具 ['submit_after_sale']；终态偏移(hitl_suspended: 期望 True, 实得 False) |
| `TRJ-088` | Skills渐进加载与售后 | #2 | `load_skill, submit_after_sale` | `load_skill` | `tool_routing_omission` | 漏调工具 ['submit_after_sale']；终态偏移(hitl_suspended: 期望 True, 实得 False) |
