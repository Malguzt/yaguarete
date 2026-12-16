"""OpenAI-compatible transport for the local llama.cpp MoE engine."""
import requests

MODEL_ID = "Qwen/Qwen3.6-35B-A3B"


class HybridCompletion:
    def __init__(self, endpoint: str, timeout: float = 120):
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout

    def supports(self, model_id: str) -> bool:
        return model_id == MODEL_ID

    def complete(self, messages: list[dict[str, str]], max_tokens: int, temperature: float) -> str:
        try:
            response = requests.post(
                f"{self.endpoint}/v1/chat/completions",
                json={
                    "model": MODEL_ID,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "stream": False,
                },
                timeout=(3, self.timeout),
            )
            response.raise_for_status()
            text = response.json()["choices"][0]["message"]["content"]
        except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as error:
            raise RuntimeError("Local llama.cpp completion unavailable") from error
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Local llama.cpp returned empty content")
        return text
