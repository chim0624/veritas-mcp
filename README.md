# veritas-mcp

面向电商导购与售后 Agent 系统的回归评测门禁与同源 MCP 工具服务，基于 Python（FastAPI / RAGAS / pytest / MCP SDK）构建：

1. **三层回归评测与防劣化 CI 门禁（IR + RAGAS + 沙盒轨迹 / `pass^k`）**：覆盖检索消融、RAG 生成忠实度/相关性、多步轨迹终态断言、单任务 Token/成本预算、跨版本回归防劣化 Diff 与坏例归因明细，任一门禁不达标或出现用例劣化即返回非零退出码阻断发布。
2. **无状态 MCP 工具服务（Streamable HTTP `/mcp`）**：将促销组合算价与多 SKU 规格对比等确定性校验逻辑暴露为标准 MCP 服务，与 Java 主编排服务及离线沙盒评测共用同一份规则实现，避免双端口径漂移。

## 架构

![veritas-mcp architecture](assets/architecture.svg)

## 评测数据

![evaluation results](assets/eval_results.svg)

评测集由 1,260 块含往期规则与近似型号干扰的电商语料与 600 条用例组成（320 条检索 + 100 条 RAGAS + 180 个轨迹任务 × 3 轮 = 540 次试验）：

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
| 效率与成本 | Avg Steps / Avg Cost | — | **2.58 步 / ¥0.0024** | `<= 3.5 / <= ¥0.005` | PASS |
| 回归防劣化（500 项跨版本 Diff） | Fixed / Regressed | — | **+165 / 0** | `Regressed <= 0` | PASS |

完整门禁报告与坏例轨迹归因表见 [results/EVAL_GATE_REPORT.md](results/EVAL_GATE_REPORT.md)。

## 实现要点

- **无状态 MCP 挂载**：将 `MCPServer.streamable_http_app(streamable_http_path="/mcp", stateless_http=True, json_response=True)` 挂载于根路径，消除子路由尾斜杠 307 重定向导致的客户端握手失败，支持多副本无状态部署。
- **权限与身份隔离**：工具显式声明 `ToolAnnotations(read_only_hint=True)`；用户身份不暴露在模型可见的 `inputSchema` 中，仅由调用方通过请求 `_meta["x-agent/userId"]` 透传。
- **Decimal 算价边界**：全程使用 `decimal.Decimal`（`ROUND_HALF_UP` 到分），处理跨店每满减、互斥券组择优、品类隔离、折扣封顶、实付底价 `0.01` 元保护与正收益凑单计算。
- **回归防劣化与坏例归因**：按基线快照（`datasets/baseline_eval_snapshot.json`）逐条比对 500 项确定性用例状态，拦截任何 `Pass -> Fail` 劣化；对全部失败试验自动生成根因分类与期望/实得状态差异表，同时核算单次试验 Token、步数与成本红线；RAGAS 在线评测按内容哈希落盘缓存，坏例迭代仅增量重评变更用例。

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
│       ├── trajectory_eval.py      # Layer 3: 轨迹、终态断言、pass^k、成本核算与坏例归因
│       └── gate_runner.py          # 跨版本回归 Diff、CI 门禁汇总与 Markdown/JSON 报告
├── assets/                         # 架构图与评测图表
├── config/eval_gate.yaml           # 门禁阈值与 Token 计费配置
├── datasets/                       # 1,260 块语料、600 条评测用例与跨版本基线快照
├── scripts/
│   ├── build_ecommerce_datasets.py # 语料与评测集构建脚本
│   └── run_eval_gate.py            # CI 门禁入口（通过返回 0，阻断返回 2）
└── tests/                          # pytest 单元测试、协议校验与回归阻断测试
```

## 运行方式

```bash
pip install -e ".[dev]"
pytest -v

# 启动 FastAPI + MCP 服务（http://127.0.0.1:9100/mcp）
uvicorn app.main:app --host 127.0.0.1 --port 9100

# 运行确定性回归与防劣化门禁（CI 默认模式）
python scripts/run_eval_gate.py --deterministic-only

# 运行完整三层回归评测（配置 .env 中 BAILIAN_API_KEY 开启在线 RAGAS）
cp .env.example .env
python scripts/run_eval_gate.py --ragas-live
```
