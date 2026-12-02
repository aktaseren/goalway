"""Tests for registry model-id mapping (Ollama-backed models)."""

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from types import SimpleNamespace
from unittest.mock import MagicMock

import gateway.router as router_module


def test_registry_has_three_free_models():
    models = json.load(
        open(os.path.join(ROOT, "config", "models.json"))
    )["models"]

    for name in ("tinyllama", "granite", "llama32"):
        assert name in models
        assert models[name]["provider"] == "openai_compatible"
        assert models[name]["model_id"]
        assert "ollama" in models[name]["url"]

    assert models["granite"]["model_id"] == "granite3.1-dense:2b"
    assert models["llama32"]["model_id"] == "llama3.2:1b"


def test_forward_request_maps_model_id(monkeypatch):
    captured = {}

    def fake_post(url, payload, headers, timeout, max_retries):
        captured["payload"] = payload
        response = MagicMock()
        response.json.return_value = {
            "choices": [
                {"message": {"role": "assistant", "content": "hi"}}
            ]
        }
        return response, 0

    monkeypatch.setattr(
        router_module, "post_with_retries", fake_post
    )

    request = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))

    class FakeRequest:
        def __init__(self):
            self.model = "granite"  # registry name
            self.messages = [{"role": "user", "content": "hello"}]
            self.conversation_id = None

        def model_dump(self):
            return {
                "model": self.model,
                "messages": self.messages,
            }

    req = FakeRequest()

    router_module.forward_request(
        req=req,
        request=request,
        model="granite",
        backend_url="http://ollama:11434/v1/chat/completions",
        provider_name="openai_compatible",
        payload_model="granite3.1-dense:2b",  # backend model id
    )

    # the backend receives the Ollama model name, not the registry
    # key; the request object is restored afterwards
    assert captured["payload"]["model"] == "granite3.1-dense:2b"
    assert req.model == "granite"


def test_model_headers_env_expansion(monkeypatch):
    from gateway.registry import model_headers, model_is_configured

    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")

    config = {
        "api_key_env": "GROQ_API_KEY",
        "headers": {"X-Title": "goalway", "Authorization": "Bearer ${GROQ_API_KEY}"},
    }

    headers = model_headers(config)

    assert headers["Authorization"] == "Bearer gsk-test"
    assert headers["X-Title"] == "goalway"
    assert model_is_configured(config) is True

    # without the key, an Authorization header is still built from
    # the empty env value, but the model reports unconfigured
    monkeypatch.delenv("GROQ_API_KEY")
    assert model_is_configured(config) is False


def test_unconfigured_hosted_model_is_not_healthy(monkeypatch):
    import gateway.registry as registry

    monkeypatch.delenv("HF_TOKEN", raising=False)

    registry.check_backend_health(
        "hf-llama",
        {
            "health_url": "https://router.huggingface.co/v1/models",
            "api_key_env": "HF_TOKEN",
        },
    )

    assert registry.MODEL_HEALTH["hf-llama"] is False


def test_health_reports_configured_flag(monkeypatch):
    import gateway.registry as registry
    from gateway.health import health_response

    monkeypatch.setattr(
        registry,
        "MODEL_REGISTRY",
        {
            "local": {"provider": "rag"},
            "hosted": {
                "provider": "openai_compatible",
                "health_url": "https://example/v1/models",
                "api_key_env": "SOME_MISSING_KEY",
            },
        },
    )
    monkeypatch.delenv("SOME_MISSING_KEY", raising=False)

    body = health_response()

    assert body["model_backends"]["local"]["configured"] is True
    assert body["model_backends"]["hosted"]["configured"] is False
    assert body["model_backends"]["hosted"]["api_key_env"] == "SOME_MISSING_KEY"


def test_unconfigured_model_returns_clear_400(monkeypatch):
    from fastapi.testclient import TestClient

    from gateway.main import app

    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    client = TestClient(app)

    response = client.post(
        "/v1/chat/completions",
        headers={"X-API-Key": "redhat-demo-key"},
        json={
            "model": "groq-llama",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 400

    detail = response.json()["detail"]

    assert "not configured" in detail["error"]
    assert "GROQ_API_KEY" in detail["hint"]
