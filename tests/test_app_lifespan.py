import asyncio
import json
from unittest import IsolatedAsyncioTestCase
from unittest.mock import MagicMock, Mock, patch

from application.router.completion_policy import CompletionPolicy
from application.router.model_types import ModelComplexity, ModelDefinition, ModelSpecialty


async def ask(app, token="test-token"):
    messages = asyncio.Queue()
    messages.put_nowait({"type": "http.request", "body": json.dumps({
        "model": "yaguarete/auto",
        "messages": [{"role": "user", "content": "hola"}],
        "max_tokens": 24,
    }).encode()})
    sent = []

    async def send(message):
        sent.append(message)

    await app({
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1", "method": "POST", "path": "/v1/chat/completions",
        "scheme": "http", "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"x-rag-token", token.encode())],
    }, messages.get, send)
    return sent[0]["status"], json.loads(sent[1]["body"])


def fake_runtime(label):
    local = ModelDefinition(f"{label}-local", ModelComplexity.SMALL, ModelSpecialty.CHAT, 1)
    remote = ModelDefinition(f"{label}-remote", ModelComplexity.SMALL, ModelSpecialty.CHAT, 0, is_remote=True)
    runtime = MagicMock()
    runtime.catalog.models = [local, remote]
    runtime.catalog.get_model.side_effect = {model.huggingface_id: model for model in runtime.catalog.models}.get
    runtime.catalog.get_rag_local_model.return_value = local
    runtime.catalog.get_default_model.return_value = local
    runtime.router_service.route_request.return_value = remote.huggingface_id
    runtime.remote.available.return_value = True
    runtime.remote.generate.side_effect = [RuntimeError("primary"), RuntimeError("backup")]
    runtime.models_handler.generate_text.return_value = label
    runtime.completions = CompletionPolicy(runtime.catalog, runtime.models_handler, runtime.remote, "backup")
    return runtime


class AppLifespan(IsolatedAsyncioTestCase):
    async def test_instances_isolate_fallback_and_close_resources(self):
        from main import create_app

        one = fake_runtime("uno")
        two = fake_runtime("dos")
        first_factory = Mock(return_value=one)
        first, second = create_app(first_factory), create_app(lambda: two)
        first_factory.assert_not_called()
        with patch.dict("os.environ", {"RAG_YAGUARETE_TOKEN": "test-token"}):
            async with first.router.lifespan_context(first), second.router.lifespan_context(second):
                self.assertEqual((await ask(first, "invalid"))[0], 401)
                status, response = await ask(first)
                self.assertEqual(status, 200)
                self.assertEqual(response["object"], "chat.completion")
                self.assertEqual(response["model"], "uno-local")
                self.assertEqual(response["choices"][0]["message"]["content"], "uno")
                status, response = await ask(second)
                self.assertEqual(status, 200)
                self.assertEqual(response["model"], "dos-local")
        for label, runtime in (("uno", one), ("dos", two)):
            runtime.start.assert_called_once_with()
            runtime.close.assert_called_once_with()
            calls = runtime.remote.generate.call_args_list
            self.assertEqual([(call.args[1], call.args[4]) for call in calls], [(f"{label}-remote", 7), ("backup", 10)])
            self.assertEqual(runtime.stats_repo.log_request.call_args.args[0]["model_id"], f"{label}-local")

    async def test_runtime_is_closed_on_partial_startup_failure(self):
        from main import create_app

        resources = Mock()
        resources.start.side_effect = RuntimeError("preload failed")
        app = create_app(lambda: resources)
        with self.assertRaisesRegex(RuntimeError, "preload failed"):
            async with app.router.lifespan_context(app):
                self.fail("startup must fail")
        resources.close.assert_called_once_with()


class GeneralInference(IsolatedAsyncioTestCase):
    async def test_remote_failure_uses_matching_local_model(self):
        from application.router.model_inference import ModelInference

        remote_model = ModelDefinition("provider", ModelComplexity.MEDIUM, ModelSpecialty.CODE, 0, is_remote=True)
        local_model = ModelDefinition("local", ModelComplexity.MEDIUM, ModelSpecialty.CODE, 1)
        catalog, router, local, remote = (Mock() for _ in range(4))
        catalog.get_model.return_value = remote_model
        catalog.find_best_local_model.return_value = local_model
        remote.generate.side_effect = [RuntimeError("offline"), "remote text"]
        local.generate_text.return_value = "local text"
        inference = ModelInference(catalog, router, local, remote)

        with self.assertLogs("application.router.model_inference"):
            self.assertEqual(inference.generate_text("hola", model_id="provider"), "local text")
        catalog.find_best_local_model.assert_called_once_with(ModelComplexity.MEDIUM, ModelSpecialty.CODE)
        local.generate_text.assert_called_once_with(
            "hola", required_complexity=ModelComplexity.MEDIUM, model_id="local", max_new_tokens=None,
            temperature=0.7, rag_chat=False,
        )
        self.assertEqual(inference.generate_text("hola", model_id="provider"), "remote text")
        self.assertEqual(local.generate_text.call_count, 1)
