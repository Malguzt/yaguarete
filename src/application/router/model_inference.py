import logging
from typing import Protocol

from application.router.completion_policy import CompletionCatalog, HybridChat, LocalCompletion
from application.router.model_types import ModelComplexity, ModelDefinition, ModelSpecialty

logger = logging.getLogger(__name__)


class InferenceCatalog(CompletionCatalog, Protocol):
    def find_best_local_model(self, complexity: ModelComplexity,
                              specialty: ModelSpecialty) -> ModelDefinition | None: ...


class PromptRouter(Protocol):
    def route_prompt(self, prompt: str, required_complexity: ModelComplexity | None = None) -> ModelDefinition: ...


class RemoteText(Protocol):
    def generate(self, model: ModelDefinition, prompt: str, max_tokens: int, temperature: float) -> str: ...


class ModelInference:
    """Route a general generation request across local and OpenRouter adapters."""

    def __init__(self, catalog: InferenceCatalog, router: PromptRouter,
                 local: LocalCompletion, remote: RemoteText, hybrid: HybridChat | None = None):
        self.catalog = catalog
        self.router = router
        self.local = local
        self.remote = remote
        self.hybrid = hybrid

    def generate_text(self, prompt: str, required_complexity: ModelComplexity | None = None,
                      model_id: str | None = None, max_new_tokens: int | None = None,
                      temperature: float = 0.7, rag_chat: bool = False) -> str:
        definition = self.catalog.get_model(model_id) if model_id else self.router.route_prompt(prompt, required_complexity)
        if not definition or not definition.supports_generation:
            raise RuntimeError("Generation failed: invalid model")
        if definition.is_remote:
            try:
                return self.remote.generate(definition, prompt, max_new_tokens or 128, temperature)
            except (RuntimeError, ValueError):
                logger.warning("Remote generation failed for %s, using local inference",
                               definition.huggingface_id, exc_info=True)
            definition = (self.catalog.find_best_local_model(definition.complexity, definition.specialty)
                          or self.catalog.get_default_model())
        if self.hybrid and self.hybrid.supports(definition.huggingface_id):
            return self.hybrid.complete([{"role": "user", "content": prompt}], max_new_tokens or 128, temperature)
        return self.local.generate_text(
            prompt, required_complexity=definition.complexity, model_id=definition.huggingface_id,
            max_new_tokens=max_new_tokens, temperature=temperature, rag_chat=rag_chat,
        )
