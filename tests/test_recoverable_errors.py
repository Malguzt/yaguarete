from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch


@skipUnless(find_spec("huggingface_hub") and find_spec("prometheus_client"), "requires Yaguarete runtime dependencies")
class ArtifactErrors(TestCase):
    def test_only_the_expected_cache_miss_falls_back_to_download(self):
        from infrastructure.transformers_engine import model_artifact_manager as artifact

        manager = artifact.ModelArtifactManager("test")
        with patch.object(artifact, "snapshot_download") as snapshot, patch.object(artifact, "HfApi") as api:
            api.return_value.model_info.return_value.siblings = []
            snapshot.side_effect = [artifact.LocalEntryNotFoundError("missing"), "/temporary/snapshot"]
            with self.assertLogs(artifact.logger, level="INFO") as logs:
                manager.ensure_local_artifacts("fake/local")
            self.assertIn("Local snapshot unavailable", logs.output[0])
            self.assertEqual([call.kwargs["local_files_only"] for call in snapshot.call_args_list], [True, False])
            snapshot.reset_mock()
            snapshot.side_effect = TypeError("unexpected")
            with self.assertRaisesRegex(TypeError, "unexpected"):
                manager.ensure_local_artifacts("fake/local")
            snapshot.assert_called_once_with(repo_id="fake/local", local_files_only=True)


@skipUnless(find_spec("numpy") and find_spec("prometheus_client"), "requires Yaguarete runtime dependencies")
class FeedbackErrors(TestCase):
    def test_metric_error_is_logged_and_feedback_remains_available(self):
        from infrastructure.observability.metrics import ROUTER_FEEDBACK_ALPHA_CURRENT
        from infrastructure.repositories.router_stats_repository import RouterStatsRepository

        with TemporaryDirectory() as folder, patch.dict("os.environ", {"ENABLE_ADAPTIVE_ALPHA": "0"}):
            repo = RouterStatsRepository(str(Path(folder) / "stats.db"))
            repo.log_request({"request_id": "one", "model_id": "local", "input_chars": 1, "output_chars": 1,
                              "duration_ms": 1, "cost": 0, "topic": "", "session_id": ""})
            with patch.object(ROUTER_FEEDBACK_ALPHA_CURRENT, "labels", side_effect=ValueError("metric")), \
                    self.assertLogs("infrastructure.repositories.router_stats_repository") as logs:
                result = repo.apply_user_feedback("one", -1, "bad", "", "manual", "test")
            self.assertLess(result["new_effectiveness"], result["old_effectiveness"])
            self.assertIn("alpha metric was unavailable", logs.output[0])
            with patch.object(ROUTER_FEEDBACK_ALPHA_CURRENT, "labels", side_effect=TypeError("unexpected")):
                with self.assertRaisesRegex(TypeError, "unexpected"):
                    repo.apply_user_feedback("one", -1, "bad", "", "manual", "test")
