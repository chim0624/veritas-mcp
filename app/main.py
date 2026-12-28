"""FastAPI ASGI entry point mounting:
1. MCP Python SDK Streamable HTTP server at `/mcp` (consumed by Java AgentScope MCP client proxy).
2. REST APIs (`/health`, `/api/v1/eval/gate`) for evaluation triggers and health checks.
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from app.config import settings
from app.eval.gate_runner import run_quality_gate
from app.mcp_server.server import mcp_server
from app.telemetry import init_telemetry

ROOT_DIR = Path(__file__).resolve().parent.parent


# Initialize MCP SDK Streamable HTTP ASGI sub-app directly at `/mcp`
# (Mounted at `/` instead of `/mcp` to avoid Starlette's 307 redirect `/mcp -> /mcp/`.)
mcp_http_app = mcp_server.streamable_http_app(
    streamable_http_path="/mcp",
    json_response=True,
    stateless_http=True,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_telemetry()
    async with mcp_server.session_manager.run():
        yield


app = FastAPI(
    title="Shop-Agent Cross-Language MCP & Evaluation Service",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": settings.otel_service_name,
        "mcp_endpoint": "/mcp",
        "mcp_transport": "streamable-http-stateless",
    }


class EvalRunRequest(BaseModel):
    ragas_live: bool = False


@app.post("/api/v1/eval/gate")
async def trigger_eval_gate(req: EvalRunRequest):
    report = run_quality_gate(
        gate_config_path=ROOT_DIR / "config" / "eval_gate.yaml",
        retrieval_dataset=ROOT_DIR / "datasets" / "retrieval_ablation.jsonl",
        generation_dataset=ROOT_DIR / "datasets" / "generation_ragas.jsonl",
        trajectory_dataset=ROOT_DIR / "datasets" / "agent_trajectory_sandbox.jsonl",
        ragas_live=req.ragas_live,
        cache_path=ROOT_DIR / "results" / "ragas_judge_cache.json",
        baseline_snapshot=ROOT_DIR / "datasets" / "baseline_eval_snapshot.json",
    )
    return report.model_dump()


# Mount at `/` so `/mcp` is served directly with HTTP 200 (zero 307 redirect)
app.mount("/", mcp_http_app)
