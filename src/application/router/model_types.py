from dataclasses import dataclass
from enum import Enum


class ModelComplexity(Enum):
    SMALL = "small"
    # Fits in single GPU easily, fast inference (e.g. <3B params)
    MEDIUM = "medium"
    # Might need quantization/offload for 7B+ on limited VRAM
    LARGE = "large"
    # Requires substantial offload / remote fallback


class ModelSpecialty(Enum):
    GENERAL = "general"
    CODE = "code"
    CHAT = "chat"
    REASONING = "reasoning"


class ModelProvider(Enum):
    LOCAL = "local"
    OPENROUTER = "openrouter"


@dataclass
class ModelDefinition:
    huggingface_id: str
    complexity: ModelComplexity
    specialty: ModelSpecialty
    # Estimated VRAM required in GB for full GPU load (FP16 typical)
    estimated_vram_gb: float
    cost_per_1k_chars: float = 0.0001
    # Default base cost
    provider: ModelProvider = ModelProvider.LOCAL
    # Where the model is hosted
    is_remote: bool = False
    # For convenience: True if provider != LOCAL
    supports_generation: bool = True
    # Normalized 0..1 signal used by routing (higher is better).
    popularity_score: float = 0.5


