from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import os

from gateway.api import router, rag_router
from gateway.config import MODEL_REGISTRY_FILE
from gateway.keys import load_api_keys
from gateway.registry import load_model_registry
from gateway.telemetry import setup_tracing
from gateway.config import MCP_ENABLED

if MCP_ENABLED:
    from gateway.mcp import mcp_router

load_model_registry(MODEL_REGISTRY_FILE)

# API key store (roles + quotas), hot-reloadable
load_api_keys()

setup_tracing()

app = FastAPI(title="Goalway")

app.include_router(router)
app.include_router(rag_router)

if MCP_ENABLED:
    app.include_router(mcp_router)


@app.on_event("startup")
def startup_tasks():
    # probe backend health immediately so the gateway is usable
    # right after rollout (no manual /admin/reload needed).
    from gateway.registry import start_background_health_refresh

    start_background_health_refresh()

    # Optional: keep the knowledge base fresh from trusted news
    # sources (NEWS_REFRESH_MINUTES, 0 = on demand only).
    from gateway.config import NEWS_REFRESH_MINUTES

    if NEWS_REFRESH_MINUTES > 0:
        import threading
        import time

        from gateway.news.ingest import refresh_news

        def _news_loop():
            time.sleep(15)  # let the stack settle first

            while True:
                try:
                    refresh_news()
                except Exception:
                    pass

                time.sleep(NEWS_REFRESH_MINUTES * 60)

        threading.Thread(
            target=_news_loop,
            name="news-refresher",
            daemon=True,
        ).start()

    # Optional: scheduled dreaming (MEMORY_DREAM_MINUTES,
    # 0 = on demand only). Consolidates transcripts into notes while
    # the gateway is idle.
    from gateway.config import MEMORY_DREAM_MINUTES

    if MEMORY_DREAM_MINUTES > 0:
        import threading
        import time

        from gateway.longterm.dream import dream

        def _dream_loop():
            time.sleep(30)

            while True:
                try:
                    dream()
                except Exception:
                    pass

                time.sleep(MEMORY_DREAM_MINUTES * 60)

        threading.Thread(
            target=_dream_loop,
            name="memory-dreamer",
            daemon=True,
        ).start()


# built-in demo console (static/index.html) + its assets
_STATIC_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "static",
)


@app.get("/ui", include_in_schema=False)
def demo_ui():
    # no-cache: the browser must revalidate (cheap 304 via ETag)
    # instead of replaying a stale console after a deployment.
    return FileResponse(
        os.path.join(_STATIC_DIR, "index.html"),
        headers={"Cache-Control": "no-cache"},
    )


app.mount(
    "/static",
    StaticFiles(directory=_STATIC_DIR),
    name="static",
)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
