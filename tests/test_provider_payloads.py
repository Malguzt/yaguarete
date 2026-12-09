import os
from unittest import TestCase
from unittest.mock import Mock, patch

import requests

from infrastructure.observability import phoenix_logs_repository as phoenix
from infrastructure.transformers_engine import openrouter_client as openrouter


class OpenRouterPayload(TestCase):
    def test_completion_success_empty_invalid_and_http_failures(self):
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test"}):
            client = openrouter.OpenRouterClient()
        with patch.object(openrouter.requests, "post") as post:
            response = post.return_value
            response.json.return_value = {"choices": [{"message": {"content": " hola "}}]}
            self.assertEqual(client.generate_text("hola", "test"), "hola")
            for payload, error in [
                ({"choices": []}, openrouter.EmptyOpenRouterCompletion),
                ({"choices": [{"message": {"content": None}}]}, openrouter.EmptyOpenRouterCompletion),
                ({"choices": [{"message": {"content": 7}}]}, openrouter.InvalidOpenRouterResponse),
                ({"choices": {}}, openrouter.InvalidOpenRouterResponse),
            ]:
                with self.subTest(payload=payload), self.assertRaises(error):
                    response.json.return_value = payload
                    client.generate_text("hola", "test")
            response.json.side_effect = ValueError("malformed JSON")
            with self.assertRaises(openrouter.InvalidOpenRouterResponse):
                client.generate_text("hola", "test")
            response.raise_for_status.side_effect = requests.HTTPError(response=Mock(status_code=402, text="quota"))
            with self.assertRaises(openrouter.OpenRouterQuotaExceeded):
                client.generate_text("hola", "test")


class PhoenixPayload(TestCase):
    def test_empty_pages_and_valid_paginated_spans(self):
        with patch.dict(os.environ, {"PHOENIX_PROJECT_IDENTIFIER": "test"}):
            repo = phoenix.PhoenixLogsRepository()
        with patch.object(phoenix.requests, "get") as get:
            first, second = Mock(), Mock()
            hit = {"attributes": {"yaguarete.request_id": "target"}}
            first.json.return_value = {"data": [{"attributes": {}}], "next_cursor": "later"}
            second.json.return_value = {"data": [hit]}
            get.side_effect = [first, second]
            self.assertEqual(repo.get_spans_by_request_ids({"target"}), {"target": hit})
            self.assertEqual(get.call_args.kwargs["params"]["cursor"], "later")

            get.side_effect = None
            get.return_value.json.return_value = {"data": []}
            with self.assertNoLogs(phoenix.logger, "WARNING"):
                self.assertEqual(repo.get_spans_by_request_ids({"target"}), {})

    def test_http_failure_and_invalid_payload_have_distinct_diagnostics(self):
        with patch.dict(os.environ, {"PHOENIX_PROJECT_IDENTIFIER": "test"}):
            repo = phoenix.PhoenixLogsRepository()
        with patch.object(phoenix.requests, "get") as get:
            for payload in ([], {"data": {}}, {"data": [{"attributes": []}]}):
                with self.subTest(payload=payload), self.assertLogs(phoenix.logger) as logs:
                    get.return_value.json.return_value = payload
                    self.assertEqual(repo.get_spans_by_request_ids({"target"}), {})
                self.assertIn("Invalid Phoenix spans response", logs.output[0])
            get.return_value.raise_for_status.side_effect = requests.HTTPError()
            with self.assertLogs(phoenix.logger) as logs:
                self.assertEqual(repo.get_spans_by_request_ids({"target"}), {})
            self.assertIn("Phoenix spans request failed", logs.output[0])
