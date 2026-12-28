# veritas-mcp

面向电商导购与售后 Agent 系统的回归评测与 MCP 工具服务，基于 Python（FastAPI / RAGAS / pytest / MCP SDK）实现：

1. **三层回归评测与 CI 校验（IR / RAGAS / 沙盒轨迹）**：覆盖检索消融、RAG 生成质量、多步工具轨迹终态、单次调用成本统计与跨版本逐例回归比对，输出失败轨迹差异明细，未达阈值或出现旧用例回归时返回非零退出码。
2. **无状态 MCP 工具服务（Streamable HTTP `/mcp`）**：将促销组合算价与多 SKU 规格对比等确定性计算独立为标准 MCP 服务，供 Java 主服务与离线评测共用同一份规则实现。

## 架构

![veritas-mcp architecture](assets/architecture.svg)

## 评测数据

![evaluation results](assets/eval_results.svg)

评测集包含 1,260 块含往期规则与近似型号干扰的电商语料和 600 条用例（320 条检索 + 100 条 RAGAS + 180 个轨迹任务 × 3 轮 = 540 次试验）：

| 层级 | 指标 | 基线 / 迭代前 | 当前实测 | 阈值 | 状态 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Layer 1 检索（可答 260 条） | Recall@5 | 59.04% | **91.73%** | `>= 0.85` | PASS |
| Layer 1 检索（可答 260 条） | MRR | 0.5181 | **0.8662** (+67.2%) | `>= 0.75` | PASS |
| Layer 1 拒答（无答案 60 条） | Abstention Accuracy | 41.67% | **98.33%** | `>= 0.90` | PASS |
| Layer 2 生成（100 条 RAGAS / `qwen-plus`） | Faithfulness | — | **0.9263** | `>= 0.85` | PASS |
| Layer 2 生成（100 条 RAGAS / `qwen-plus`） | Answer Relevancy | 0.7700 | **0.8004** | `>= 0.80` | PASS |
| Layer 3 轨迹（180 × 3 = 540 runs） | Tool Selection Accuracy | — | **98.52%** | `>= 0.90` | PASS |
| Layer 3 稳定性 | `pass^3`（`pass@3=100%`） | — | **90.00%** | `>= 0.80` | PASS |
| Layer 3 权限约束 | Unauthorized Tool Call Rate | — | **0.00%** | `<= 0.00` | PASS |
| 成本与步数 | Avg Steps / Avg Cost | — | **2.58 步 / ¥0.0024** | `<= 3.5 / <= ¥0.005` | PASS |
| 回归比对（500 项跨版本对比） | Fixed / Regressed | — | **+165 / 0** | `Regressed <= 0` | PASS |

完整报告与失败轨迹明细见 [results/EVAL_GATE_REPORT.md](results/EVAL_GATE_REPORT.md)。

## 实现要点

- **无状态 MCP 挂载**：将 `MCPServer.streamable_http_app(streamable_http_path="/mcp", stateless_http=True, json_response=True)` 挂载于根路径，消除子路由尾斜杠 307 重定向导致的客户端握手失败，支持多副本无状态部署。
- **权限与身份隔离**：工具显式声明 `ToolAnnotations(read_only_hint=True)`；用户身份不进入模型可见的 `inputSchema`，仅由调用方通过请求 `_meta["x-agent/userId"]` 透传。
- **Decimal 算价边界**：全程使用 `decimal.Decimal`（`ROUND_HALF_UP` 到分），处理跨店每满减、互斥券组择优、品类隔离、折扣封顶、实付底价 `0.01` 元保护与正收益凑单计算。
- **回归比对与失败归因**：按基线快照（`datasets/baseline_eval_snapshot.json`）逐条比对 500 项确定性用例，拦截任何 `Pass -> Fail` 回归；对失败试验自动输出根因分类与期望/实得状态差异，并核算单次试验步数、Token 与调用成本；RAGAS 在线评测按内容哈希落盘缓存，迭代时仅重评变更用例。

## 目录结构

```text
├── app/
│   ├── main.py                     # FastAPI 入口，挂载无状态 /mcp 与 /api/v1/eval/gate
│   ├── config.py                   # pydantic-settings 配置
│   ├── telemetry.py                # OpenTelemetry Tracer 与 Span 封装
│   ├── mcp_server/
│   │   ├── server.py               # MCPServer 工具注册、ToolAnnotations 与 _meta 身份解析
│   │   ├── promo_engine.py         # Decimal 促销叠加求解
│   │   ├── spec_comparator.py      # SKU 差异矩阵与约束评分
│   │   └── schemas.py              # Pydantic v2 模型定义
│   └── eval/
│       ├── retrieval_eval.py       # Layer 1: 分桶检索指标、逐例状态与 /rag/eval 适配
│       ├── ragas_eval.py           # Layer 2: RAGAS 评测（重试与内容哈希缓存）
│       ├── trajectory_eval.py      # Layer 3: 轨迹、终态断言、pass^k、成本统计与失败归因
│       └── gate_runner.py          # 跨版本回归比对、CI 校验与 Markdown/JSON 报告生成
├── assets/                         # 架构图与评测图表
├── config/eval_gate.yaml           # 校验阈值与 Token 计费配置
├── datasets/                       # 1,260 块语料、600 条评测用例与基线快照
├── scripts/
│   ├── build_ecommerce_datasets.py # 语料与评测集构建脚本
│   └── run_eval_gate.py            # CI 入口（通过返回 0，失败返回 2）
└── tests/                          # pytest 单元测试、协议校验与回归阻断测试
```

## 运行方式

```bash
pip install -e ".[dev]"
pytest -v

# 启动 FastAPI + MCP 服务（http://127.0.0.1:9100/mcp）
uvicorn app.main:app --host 127.0.0.1 --port 9100

# 运行确定性回归校验（CI 默认模式）
python scripts/run_eval_gate.py --deterministic-only

# 运行完整三层回归评测（配置 .env 中 BAILIAN_API_KEY 开启在线 RAGAS）
cp .env.example .env
python scripts/run_eval_gate.py --ragas-live
```
