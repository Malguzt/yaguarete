from dataclasses import dataclass
from typing import Callable, Protocol

from application.router.model_types import ModelComplexity, ModelDefinition


class CompletionCatalog(Protocol):
    def get_model(self, model_id: str) -> ModelDefinition | None: ...
    def get_default_model(self) -> ModelDefinition: ...
    def get_rag_local_model(self) -> ModelDefinition: ...


class RemoteCompletion(Protocol):
    def available(self) -> bool: ...
    def generate(self, prompt: str, model_id: str, max_tokens: int, temperature: float, timeout: int) -> str: ...


class LocalCompletion(Protocol):
    def generate_text(self, prompt: str, required_complexity: ModelComplexity | None = None,
                      model_id: str | None = None, max_new_tokens: int | None = None,
                      temperature: float = 0.7, rag_chat: bool = False) -> str: ...


class HybridChat(Protocol):
    def supports(self, model_id: str) -> bool: ...
    def complete(self, messages: list[dict[str, str]], max_tokens: int, temperature: float) -> str: ...


@dataclass(frozen=True)
class Completion:
    model_id: str
    text: str


class CompletionPolicy:
    def __init__(self, catalog: CompletionCatalog, local: LocalCompletion, remote: RemoteCompletion,
                 remote_backup: str, hybrid: HybridChat | None = None):
        self.catalog = catalog
        self.local = local
        self.remote = remote
        self.remote_backup = remote_backup
        self.hybrid = hybrid

    def generate(self, prompt: str, model_id: str, max_tokens: int | None, temperature: float | None,
                 rag: bool, selected: Callable[[str], None],
                 messages: list[dict[str, str]] | None = None) -> Completion:
        primary = self.catalog.get_model(model_id)

        def local(definition: ModelDefinition | None, identifier: str) -> Completion:
            selected(identifier)
            if self.hybrid and self.hybrid.supports(identifier):
                return Completion(identifier, self.hybrid.complete(
                    messages if messages is not None else [{"role": "user", "content": prompt}],
                    max_tokens or 128, temperature if temperature is not None else 0.7,
                ))
            return Completion(identifier, self.local.generate_text(
                prompt, required_complexity=definition.complexity if definition else None, model_id=identifier,
                max_new_tokens=max_tokens, temperature=temperature if temperature is not None else 0.7,
                rag_chat=rag,
            ))

        def remote(identifier: str, timeout: int) -> Completion:
            selected(identifier)
            return Completion(identifier, self.remote.generate(
                prompt, identifier, max_tokens or 128, temperature or 0, timeout,
            ))

        try:
            return remote(model_id, 7) if rag and primary and primary.is_remote else local(primary, model_id)
        except Exception:
            if rag and self.remote_backup and self.remote_backup != model_id and self.remote.available():
                try:
                    return remote(self.remote_backup, 10)
                except Exception:
                    fallback = self._fallback(primary, rag)
                    if primary and fallback.huggingface_id == primary.huggingface_id:
                        raise
                    return local(fallback, fallback.huggingface_id)
            fallback = self._fallback(primary, rag)
            if fallback.huggingface_id == model_id:
                raise
            return local(fallback, fallback.huggingface_id)

    def _fallback(self, primary: ModelDefinition | None, rag: bool) -> ModelDefinition:
        if rag:
            preferred = self.catalog.get_rag_local_model()
            if not primary or preferred.huggingface_id != primary.huggingface_id:
                return preferred
        return self.catalog.get_default_model()
