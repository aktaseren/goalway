import json
import os
import re

import requests

MODEL_REGISTRY = {}
MODEL_HEALTH = {}

def load_model_registry(registry_file: str):
    global MODEL_REGISTRY

    with open(registry_file, "r") as f:
        MODEL_REGISTRY = json.load(f)["models"]

    return MODEL_REGISTRY

def get_model_config(model_name: str):
    return MODEL_REGISTRY.get(model_name)

def list_models():
    return list(MODEL_REGISTRY.keys())

def model_is_configured(model_config: dict) -> bool:
    """Hosted providers declare api_key_env; without the env var the
    model is simply not configured (not broken)."""
    key_env = model_config.get("api_key_env", "")

    if key_env and not os.getenv(key_env):
        return False

    return True


def model_headers(model_config: dict) -> dict:
    """
    Per-model request headers with ${ENV} expansion.

    models.json example:
        "headers": {"Authorization": "Bearer ${GROQ_API_KEY}"}
    """
    headers = {}

    for name, value in (model_config.get("headers") or {}).items():
        expanded = str(value)

        for match in re.findall(r"\$\{([A-Z0-9_]+)\}", expanded):
            expanded = expanded.replace(
                "${" + match + "}", os.getenv(match, "")
            )

        headers[name] = expanded

    key_env = model_config.get("api_key_env", "")
    api_key = os.getenv(key_env, "") if key_env else ""

    if api_key and "Authorization" not in headers:
        headers["Authorization"] = f"Bearer {api_key}"

    return headers


def check_backend_health(model_name: str, model_config: dict):
    # Local providers (e.g. the built-in "rag" model) have no backend
    # service to probe -- they are always healthy.
    if not model_config.get("health_url"):
        MODEL_HEALTH[model_name] = True
        return

    # Hosted provider without its API key -> not configured.
    if not model_is_configured(model_config):
        MODEL_HEALTH[model_name] = False
        return

    try:
        response = requests.get(
            model_config["health_url"],
            headers=model_headers(model_config),
            timeout=5
        )
        MODEL_HEALTH[model_name] = response.status_code == 200
    except Exception:
        MODEL_HEALTH[model_name] = False

def refresh_health():
    for name, model_config in MODEL_REGISTRY.items():
        check_backend_health(name, model_config)
    return MODEL_HEALTH

def is_model_healthy(model_name: str):
    # Local providers (e.g. the built-in "rag" model) have no
    # backend service — always healthy, regardless of probe state.
    config = MODEL_REGISTRY.get(model_name) or {}

    if not config.get("health_url"):
        return True

    return MODEL_HEALTH.get(model_name, False)


def start_background_health_refresh(interval_seconds: int = 60):
    """
    Probe all backend health endpoints on startup and keep refreshing
    them in the background so the gateway is usable immediately after
    a rollout (no manual /admin/reload needed).

    Probes run every few seconds while the stack is still settling
    (backends boot at different rates), then relax to the normal
    interval once health is stable.
    """
    import threading
    import time

    def _loop():
        settle_interval = 5
        stable_count = 0

        while True:
            try:
                before = dict(MODEL_HEALTH)
                refresh_health()

                if MODEL_HEALTH and MODEL_HEALTH == before:
                    stable_count += 1
                else:
                    stable_count = 0
            except Exception:
                pass

            time.sleep(
                interval_seconds
                if stable_count >= 3
                else settle_interval
            )

    thread = threading.Thread(
        target=_loop,
        name="backend-health-refresher",
        daemon=True,
    )
    thread.start()
    return thread