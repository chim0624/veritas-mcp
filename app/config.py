from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    host: str = "127.0.0.1"
    port: int = 9100

    # DashScope Bailian (OpenAI-compatible API)
    bailian_api_key: str = ""
    bailian_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    bailian_judge_model: str = "qwen-plus"
    bailian_embedding_model: str = "text-embedding-v4"

    # Upstream Java service URL
    agent_base_url: str = "http://127.0.0.1:9090/api/agent"

    # OpenTelemetry / Langfuse OTLP
    otel_exporter_otlp_endpoint: str = ""
    otel_service_name: str = "shop-agent-mcp-eval"


settings = Settings()
