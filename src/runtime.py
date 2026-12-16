import os
import socket
from contextlib import ExitStack
from dataclasses import dataclass
from math import floor
from urllib.parse import urlparse

import psutil
import torch
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from application.router.completion_policy import CompletionPolicy
from application.router.model_inference import ModelInference
from application.router.phoenix_feedback_scheduler import PhoenixFeedbackScheduler
from application.router.quality_evaluator import QualityEvaluator
from application.router.router_service import RouterService
from infrastructure.hybrid_completion import HybridCompletion
from infrastructure.observability.hardware_metrics_collector import HardwareMetricsCollector
from infrastructure.observability.metrics import NODE_NAME
from infrastructure.observability.phoenix_logs_repository import PhoenixLogsRepository
from infrastructure.observability.router_metrics import PrometheusRouterMetrics
from infrastructure.repositories.router_stats_repository import RouterStatsRepository
from infrastructure.transformers_engine.embedding_engine import EmbeddingEngine
from infrastructure.transformers_engine.model_catalog import ModelCatalog
from infrastructure.transformers_engine.model_router import ModelRouter
from infrastructure.transformers_engine.models_handler import ModelsHandler
from infrastructure.transformers_engine.remote_inference import GeneralRemote, RagRemote


def configure_cpu_threads() -> None:
    """
    Configure PyTorch CPU threading to better use host CPUs while avoiding
    oversubscription with BLAS/OpenMP pools.
    """
    logical_cores = os.cpu_count() or 4
    physical_cores = psutil.cpu_count(logical=False) or logical_cores

    default_intra_threads = max(1, floor(physical_cores * 0.8))
    default_interop_threads = max(1, min(8, floor(default_intra_threads / 4)))

    intra_threads = int(os.getenv("TORCH_NUM_THREADS", str(default_intra_threads)))
    interop_threads = int(os.getenv("TORCH_NUM_INTEROP_THREADS", str(default_interop_threads)))

    os.environ.setdefault("OMP_NUM_THREADS", str(intra_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(intra_threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(intra_threads))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(intra_threads))

    torch.set_num_threads(max(1, intra_threads))
    try:
        torch.set_num_interop_threads(max(1, interop_threads))
    except RuntimeError:
        pass

    print(
        "[INFO] CPU thread tuning applied: "
        f"logical={logical_cores}, physical={physical_cores}, intra={torch.get_num_threads()}, "
        f"interop={interop_threads}, OMP={os.getenv('OMP_NUM_THREADS')}"
    )


def setup_telemetry() -> TracerProvider | None:
    """Sets up OpenTelemetry tracing exporting to Arize Phoenix."""
    if os.getenv("OTEL_ENABLED", "1") not in ("1", "true", "yes", "on", "TRUE", "True"):
        print("[INFO] OpenTelemetry disabled by OTEL_ENABLED")
        return

    resource = Resource(attributes={"service.name": "yaguarete"})

    endpoint_base = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318").rstrip("/")
    endpoint = f"{endpoint_base}/v1/traces"
    parsed = urlparse(endpoint_base)
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=1.0):
            pass
    except OSError as e:
        print(f"[WARNING] OpenTelemetry endpoint unavailable ({host}:{port}). Tracing disabled. error={e}")
        return

    provider = TracerProvider(resource=resource)
    schedule_delay_ms = max(100, int(os.getenv("OTEL_BSP_SCHEDULE_DELAY_MS", "500")))
    processor = BatchSpanProcessor(
        OTLPSpanExporter(endpoint=endpoint),
        schedule_delay_millis=schedule_delay_ms,
    )

    provider.add_span_processor(processor)
    print(f"[INFO] OpenTelemetry tracing enabled on {endpoint} (batch_delay_ms={schedule_delay_ms})")
    return provider


@dataclass
class Runtime:
    node_name: str
    catalog: ModelCatalog
    models_handler: ModelsHandler
    stats_repo: RouterStatsRepository
    embedding_engine: EmbeddingEngine
    router_service: RouterService
    phoenix_feedback_scheduler: PhoenixFeedbackScheduler
    metrics_collector: HardwareMetricsCollector
    remote: RagRemote
    completions: CompletionPolicy
    tracer: trace.Tracer
    resources: ExitStack

    def start(self):
        self.resources.callback(self.models_handler.close)
        if not os.getenv("YAGUARETE_LLAMA_CPP_URL", "").strip():
            self.models_handler.preload_models()
        self.resources.callback(self.metrics_collector.stop)
        self.metrics_collector.start()
        self.resources.callback(self.phoenix_feedback_scheduler.stop)
        self.phoenix_feedback_scheduler.start()

    def close(self):
        self.resources.close()

    @staticmethod
    def metrics():
        return generate_latest(), CONTENT_TYPE_LATEST


def build_runtime():
    configure_cpu_threads()
    models = ModelsHandler()
    catalog = ModelCatalog()
    metrics = PrometheusRouterMetrics()
    stats = RouterStatsRepository()
    embeddings = EmbeddingEngine()
    router = RouterService(stats, embeddings, catalog, metrics)
    hybrid_url = os.getenv("YAGUARETE_LLAMA_CPP_URL", "").strip()
    hybrid = HybridCompletion(hybrid_url, float(os.getenv("YAGUARETE_LLAMA_CPP_TIMEOUT", "120"))) if hybrid_url else None
    inference = ModelInference(catalog, ModelRouter(catalog), models, GeneralRemote(), hybrid)
    scheduler = PhoenixFeedbackScheduler(stats, QualityEvaluator(inference), PhoenixLogsRepository(), catalog, metrics)
    telemetry = setup_telemetry()
    resources = ExitStack()
    if telemetry:
        resources.callback(telemetry.shutdown)
    tracer = (telemetry or trace.get_tracer_provider()).get_tracer("yaguarete.router")
    remote = RagRemote()
    remote_backup = (os.getenv("RAG_OPENROUTER_FALLBACK_MODEL", "openai/gpt-4o-mini").strip()
                     if os.getenv("OPENROUTER_API_KEY", "").strip() else "")
    completions = CompletionPolicy(catalog, inference, remote, remote_backup, hybrid)
    return Runtime(NODE_NAME, catalog, models, stats, embeddings, router, scheduler,
                   HardwareMetricsCollector(interval=5), remote, completions, tracer, resources)
