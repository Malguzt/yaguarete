import ast
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from application.router.cognitive_planner import CognitivePlanner
from application.router.drift_detector import DriftDetector
from application.router.model_types import ModelComplexity, ModelDefinition, ModelSpecialty
from application.router.phoenix_feedback_scheduler import PhoenixFeedbackScheduler
from application.router.router_service import RouterService


class RouterPorts(TestCase):
    def test_policies_do_not_import_infrastructure_or_model_runtimes(self):
        source = Path(__file__).resolve().parents[1] / "src" / "application"
        forbidden = {"infrastructure", "torch", "transformers", "prometheus_client", "requests", "sqlite3"}
        for path in source.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                modules = ([item.name for item in node.names] if isinstance(node, ast.Import)
                           else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
                for module in modules:
                    self.assertNotIn(module.split(".")[0], forbidden, str(path))

    def test_planner_and_router_work_with_fake_inference_and_catalog(self):
        generator = Mock()
        generator.generate_text.return_value = "MEDIUM"
        self.assertEqual(CognitivePlanner(generator).estimate_load("pregunta"), ModelComplexity.MEDIUM)
        model = ModelDefinition("local", ModelComplexity.MEDIUM, ModelSpecialty.CHAT, 1)
        catalog = Mock()
        catalog.get_generation_models.return_value = []
        catalog.get_default_model.return_value = model
        stats = Mock()
        stats.get_similar_performance.return_value = {}
        stats.get_last_session_input.return_value = None
        router = RouterService(stats, Mock(), catalog, Mock())
        self.assertEqual(router.route_request("pregunta", "session", [1.0]), "local")
        stats.log_session_input.assert_called_once_with("session", "pregunta", [1.0])

    def test_drift_reports_cooldown_to_the_metrics_port(self):
        stats, metrics = Mock(), Mock()
        stats.get_model_effectiveness_window_stats.return_value = {
            "drift_delta": -0.8, "recent_count": 200, "baseline_count": 300,
        }
        with patch.dict("os.environ", {"ENABLE_DRIFT_DETECTION": "1", "ROUTER_DRIFT_THRESHOLD": "-0.2"}):
            self.assertTrue(DriftDetector(stats, metrics).should_skip_model("local"))
        metrics.set_drift.assert_called_once_with("local", -0.8)
        metrics.drift_event.assert_called_once_with("local", "cooldown_drift")
        metrics.set_cooldown.assert_called_with("local", True)

    def test_feedback_uses_the_injected_catalog_spans_and_metrics(self):
        stats, analysis, spans, catalog, metrics = (Mock() for _ in range(5))
        model = ModelDefinition("local", ModelComplexity.SMALL, ModelSpecialty.GENERAL, 1)
        catalog.get_generation_models.return_value = [model]
        spans.get_spans_by_request_ids.return_value = {
            "request": {"attributes": {"yaguarete.input": "hola", "yaguarete.output": "respuesta"}},
        }
        analysis.evaluate_response.return_value = {"judge_score": 1, "format_score": 1, "density_score": 1}
        scheduler = PhoenixFeedbackScheduler(stats, analysis, spans, catalog, metrics)
        scheduler.register_completed_request("request", "local", 40)
        scheduler._process_pending_batch()
        analysis.evaluate_response.assert_called_once_with("hola", "respuesta", analysis_model_id="local")
        metrics.record_quality.assert_called_once_with("local", 1, 10, 1)
