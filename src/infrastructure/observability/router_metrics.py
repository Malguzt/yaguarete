from infrastructure.observability.metrics import (
    ROUTER_AVG_TIME_PER_CHAR,
    ROUTER_HALLUCINATION_SCORE,
    ROUTER_MODEL_COOLDOWN,
    ROUTER_MODEL_DRIFT_EVENTS_TOTAL,
    ROUTER_MODEL_DRIFT_SCORE,
    ROUTER_MODEL_EFFECTIVENESS,
)


class PrometheusRouterMetrics:
    def set_cooldown(self, model_id: str, active: bool) -> None:
        ROUTER_MODEL_COOLDOWN.labels(model_id=model_id).set(int(active))

    def set_drift(self, model_id: str, value: float) -> None:
        ROUTER_MODEL_DRIFT_SCORE.labels(model_id=model_id).set(value)

    def drift_event(self, model_id: str, event: str) -> None:
        ROUTER_MODEL_DRIFT_EVENTS_TOTAL.labels(model_id=model_id, event=event).inc()

    def record_quality(self, model_id: str, effectiveness: float, time_per_char: float,
                       hallucination: float) -> None:
        ROUTER_MODEL_EFFECTIVENESS.labels(model_id=model_id).set(effectiveness)
        ROUTER_AVG_TIME_PER_CHAR.labels(model_id=model_id).set(time_per_char)
        ROUTER_HALLUCINATION_SCORE.labels(model_id=model_id).set(hallucination)
