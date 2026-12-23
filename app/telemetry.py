"""OpenTelemetry tracing setup (OTLP HTTP exporter compatible with Langfuse / Jaeger)."""

from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

from app.config import settings

_INITIALIZED = False


def init_telemetry(enable_console: bool = False) -> trace.Tracer:
    global _INITIALIZED
    if not _INITIALIZED:
        resource = Resource.create({"service.name": settings.otel_service_name})
        provider = TracerProvider(resource=resource)
        if settings.otel_exporter_otlp_endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            exporter = OTLPSpanExporter(endpoint=settings.otel_exporter_otlp_endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
        elif enable_console:
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)
        _INITIALIZED = True
    return trace.get_tracer(settings.otel_service_name)


@contextmanager
def traced_span(name: str, attributes: dict[str, Any] | None = None):
    tracer = init_telemetry()
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for k, v in attributes.items():
                if v is not None:
                    span.set_attribute(k, v if isinstance(v, (bool, int, float, str)) else str(v))
        yield span
