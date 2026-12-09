import time
from threading import Lock

from infrastructure.observability.metrics import MODEL_GENERATION_SECONDS, MODEL_SELECTION_TOTAL
from infrastructure.transformers_engine.openrouter_client import OpenRouterClient, OpenRouterQuotaExceeded


class RagRemote:
    def __init__(self):
        self._retry_at = 0.0
        self._lock = Lock()

    def available(self):
        with self._lock:
            return time.monotonic() >= self._retry_at

    def generate(self, prompt, model_id, max_tokens, temperature, timeout):
        try:
            return OpenRouterClient().generate_text(
                prompt, model_id, max_tokens=max_tokens, temperature=temperature, timeout=timeout,
            )
        except OpenRouterQuotaExceeded:
            with self._lock:
                self._retry_at = time.monotonic() + 300
            print("[WARNING] OpenRouter quota reached, temporarily using local routing for the RAG")
            raise


class GeneralRemote:
    def generate(self, definition, prompt, max_tokens, temperature):
        model_id, complexity = definition.huggingface_id, definition.complexity.value
        MODEL_SELECTION_TOTAL.labels(model_id=model_id, complexity=complexity,
                                     specialty=definition.specialty.value).inc()
        started = time.perf_counter()
        status = "error"
        try:
            output = OpenRouterClient().generate_text(prompt, model_id, max_tokens, temperature)
            status = "success"
            return output
        finally:
            MODEL_GENERATION_SECONDS.labels(model_id=model_id, complexity=complexity,
                                            status=status).observe(time.perf_counter() - started)
