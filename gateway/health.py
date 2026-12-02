from gateway.registry import (
    get_model_config,
    list_models,
    model_is_configured,
    MODEL_HEALTH,
)

def health_response():
    # Per-model backend info so operators can see WHY a model is
    # unhealthy: a registry entry whose backend service is not
    # deployed in this namespace.
    model_backends = {}

    for name in list_models():
        config = get_model_config(name) or {}

        model_backends[name] = {
            "provider": config.get("provider", "unknown"),
            "health_url": config.get("health_url", ""),
            "local": not config.get("health_url"),
            "api_key_env": config.get("api_key_env", ""),
            "configured": model_is_configured(config),
        }

    return {
        "status": "healthy",
        "models": list_models(),
        "model_health": MODEL_HEALTH,
        "model_backends": model_backends,
    }

