import hmac
import os
import time
import uuid
from typing import Optional

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = "yaguarete/auto"
    messages: list[ChatMessage]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = None
    stream: Optional[bool] = False
    user: Optional[str] = None


class ChatCompletionResponseChoice(BaseModel):
    message: ChatMessage
    index: int = 0
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{int(time.time())}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionResponseChoice]
    usage: dict[str, int] = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }


class FeedbackSignal(BaseModel):
    score: Optional[float] = None
    label: Optional[str] = None
    rating: Optional[int] = None
    comment: Optional[str] = None
    source: Optional[str] = "user"
    user: Optional[str] = None


class FeedbackRequest(FeedbackSignal):
    request_id: Optional[str] = None
    completion_id: Optional[str] = None


class FeedbackResponse(BaseModel):
    status: str
    request_id: str
    completion_id: str
    feedback_score: float
    feedback_label: str
    effectiveness_old: float
    effectiveness_new: float
    feedback_alpha: float


def _resolve_feedback_target(request_id: Optional[str], completion_id: Optional[str]) -> tuple[str, str]:
    raw_request_id = (request_id or "").strip()
    raw_completion_id = (completion_id or "").strip()

    if not raw_request_id and not raw_completion_id:
        raise HTTPException(
            status_code=400,
            detail="request_id or completion_id is required",
        )

    if raw_request_id:
        resolved_request_id = raw_request_id
        return resolved_request_id, f"chatcmpl-{resolved_request_id}"

    prefix = "chatcmpl-"
    if raw_completion_id.startswith(prefix):
        resolved_request_id = raw_completion_id[len(prefix):].strip()
    else:
        resolved_request_id = raw_completion_id

    if not resolved_request_id:
        raise HTTPException(status_code=400, detail="Invalid completion_id")
    return resolved_request_id, f"chatcmpl-{resolved_request_id}"


def _normalize_feedback_signal(score: Optional[float], label: Optional[str], rating: Optional[int]) -> tuple[float, str]:
    positive_labels = {"up", "thumbs_up", "like", "liked", "positive", "good"}
    negative_labels = {"down", "thumbs_down", "dislike", "negative", "bad"}
    neutral_labels = {"neutral", "meh", "mixed"}

    canonical_label = (label or "").strip().lower()

    if rating is not None:
        if rating not in (-1, 0, 1):
            raise HTTPException(status_code=400, detail="rating must be one of -1, 0, 1")
        score_value = float(rating)
        if not canonical_label:
            canonical_label = "thumbs_up" if rating > 0 else "thumbs_down" if rating < 0 else "neutral"
    elif score is not None:
        score_value = float(score)
    elif canonical_label in positive_labels:
        score_value = 1.0
    elif canonical_label in negative_labels:
        score_value = -1.0
    elif canonical_label in neutral_labels:
        score_value = 0.0
    else:
        raise HTTPException(status_code=400, detail="Provide at least one valid signal: score, rating or label")

    if score_value < -1.0 or score_value > 1.0:
        raise HTTPException(status_code=400, detail="score must be between -1 and 1")

    if canonical_label in positive_labels:
        canonical_label = "thumbs_up"
    elif canonical_label in negative_labels:
        canonical_label = "thumbs_down"
    elif canonical_label in neutral_labels:
        canonical_label = "neutral"
    else:
        canonical_label = "custom"

    return score_value, canonical_label


def _apply_feedback_to_request(
    stats_repo,
    request_id: str,
    completion_id: str,
    payload: FeedbackSignal,
) -> FeedbackResponse:
    if not stats_repo.request_exists(request_id):
        raise HTTPException(status_code=404, detail=f"request_id not found: {request_id}")

    feedback_score, feedback_label = _normalize_feedback_signal(payload.score, payload.label, payload.rating)
    feedback_comment = (payload.comment or "").strip()[:2000]
    feedback_source = (payload.source or "user").strip().lower()[:64] or "user"
    feedback_user = (payload.user or "").strip()[:128]

    updated = stats_repo.apply_user_feedback(
        request_id=request_id,
        feedback_score=feedback_score,
        feedback_label=feedback_label,
        feedback_comment=feedback_comment,
        feedback_source=feedback_source,
        feedback_user=feedback_user,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"request_id not found: {request_id}")

    alpha = float(updated.get("feedback_alpha", os.getenv("ROUTER_FEEDBACK_ALPHA", "0.35")))
    alpha = max(0.01, min(alpha, 0.95))
    return FeedbackResponse(
        status="accepted",
        request_id=request_id,
        completion_id=completion_id,
        feedback_score=feedback_score,
        feedback_label=feedback_label,
        effectiveness_old=updated["old_effectiveness"],
        effectiveness_new=updated["new_effectiveness"],
        feedback_alpha=alpha,
    )


def create_router(runtime):
    router = APIRouter()

    @router.get("/health")
    async def health():
        return {"status": "ok", "node": runtime().node_name}


    @router.get("/v1/models")
    async def list_models():
        catalog = runtime().catalog
        available_models = []
        for model_def in catalog.models:
            available_models.append(
                {
                    "id": model_def.huggingface_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "yaguarete" if not model_def.is_remote else model_def.provider.value,
                    "complexity": model_def.complexity.value,
                    "specialty": model_def.specialty.value,
                    "is_remote": model_def.is_remote,
                    "supports_generation": model_def.supports_generation,
                    "provider": model_def.provider.value,
                    "cost_per_1k_chars": model_def.cost_per_1k_chars,
                    "estimated_vram_gb": model_def.estimated_vram_gb,
                }
            )
        return {"object": "list", "data": available_models}


    @router.post("/v1/chat/completions", response_model=ChatCompletionResponse)
    def chat_completions(
        request: ChatCompletionRequest,
        x_rag_token: str | None = Header(default=None),
    ):
        resources = runtime()
        rag = x_rag_token is not None
        if rag:
            expected_token = os.getenv("RAG_YAGUARETE_TOKEN", "")
            if not expected_token or not hmac.compare_digest(x_rag_token.encode(), expected_token.encode()):
                raise HTTPException(status_code=401, detail="Invalid RAG credential")
            if request.model != "yaguarete/auto":
                raise HTTPException(status_code=400, detail="RAG requires automatic routing")

        user_messages = [m.content for m in request.messages if m.role == "user"]
        if not user_messages:
            raise HTTPException(status_code=400, detail="No user messages found")

        prompt = user_messages[-1]
        session_id = request.user or "default-session"
        request_id = str(uuid.uuid4())
        start_time = time.perf_counter()

        try:
            with resources.tracer.start_as_current_span("yaguarete.chat_completion") as span:
                span.set_attribute("yaguarete.request_id", request_id)
                span.set_attribute("yaguarete.session_id", session_id)
                if not rag:
                    span.set_attribute("yaguarete.input", prompt[:8000])

                embedding = resources.embedding_engine.get_embedding(prompt)
                catalog = resources.catalog

                if not request.model or request.model == "yaguarete/auto":
                    model_id = resources.router_service.route_request(
                        prompt, session_id, embedding, rag=rag,
                        remote_available=not rag or resources.remote.available(),
                    )
                else:
                    model_id = request.model
                    explicit_model = catalog.get_model(model_id)
                    if explicit_model is None:
                        raise HTTPException(status_code=400, detail=f"Unknown model: {model_id}")
                    if not explicit_model.supports_generation:
                        raise HTTPException(status_code=400, detail=f"Model does not support generation: {model_id}")

                completion = resources.completions.generate(
                    prompt, model_id, request.max_tokens, request.temperature, rag,
                    lambda identifier: span.set_attribute("yaguarete.model_id", identifier),
                    messages=[{"role": message.role, "content": message.content} for message in request.messages],
                )
                model_id, response_text = completion.model_id, completion.text

                if rag:
                    print(f"[INFO] RAG completion served by: {model_id}")
                duration_ms = (time.perf_counter() - start_time) * 1000
                span.set_attribute("yaguarete.duration_ms", duration_ms)
                if not rag:
                    span.set_attribute("yaguarete.output", response_text[:8000])

                cost = 0.0
                for m in catalog.models:
                    if m.huggingface_id == model_id:
                        cost = (len(prompt) + len(response_text)) * (m.cost_per_1k_chars / 1000)
                        break

                resources.stats_repo.log_request(
                    {
                        "model_id": model_id,
                        "request_id": request_id,
                        "input_chars": len(prompt),
                        "output_chars": len(response_text),
                        "duration_ms": duration_ms,
                        "cost": cost,
                        "topic": "general",
                        "session_id": session_id,
                        "embedding": embedding,
                        "format_score": 1.0,
                        "density_score": 1.0,
                        "judge_score": 1.0,
                        "sentiment_score": 0.0,
                    }
                )

                # Deferred quality process: starts after inactivity window.
                resources.phoenix_feedback_scheduler.register_completed_request(
                    request_id=request_id,
                    model_id=model_id,
                    duration_ms=duration_ms,
                )

            return ChatCompletionResponse(
                id=f"chatcmpl-{request_id}",
                model=model_id,
                choices=[
                    ChatCompletionResponseChoice(
                        message=ChatMessage(role="assistant", content=response_text),
                        index=0,
                        finish_reason="stop",
                    )
                ],
                usage={
                    "prompt_tokens": len(prompt.split()),
                    "completion_tokens": len(response_text.split()),
                    "total_tokens": len(prompt.split()) + len(response_text.split()),
                },
            )
        except HTTPException:
            raise
        except Exception as e:
            print(f"[ERROR] Generation failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))


    @router.post("/v1/feedback", response_model=FeedbackResponse)
    async def submit_feedback(request: FeedbackRequest):
        request_id, completion_id = _resolve_feedback_target(request.request_id, request.completion_id)
        return _apply_feedback_to_request(runtime().stats_repo, request_id, completion_id, request)


    @router.post("/v1/chat/completions/{completion_id}/feedback", response_model=FeedbackResponse)
    async def submit_completion_feedback(completion_id: str, request: FeedbackSignal):
        request_id, resolved_completion_id = _resolve_feedback_target(None, completion_id)
        return _apply_feedback_to_request(runtime().stats_repo, request_id, resolved_completion_id, request)


    @router.get("/metrics")
    async def metrics():
        body, content_type = runtime().metrics()
        return Response(body, media_type=content_type)

    return router
