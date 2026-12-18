import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.routes import create_router


def build_runtime():
    from runtime import build_runtime as create_runtime

    return create_runtime()


def create_app(runtime_factory=build_runtime):
    @asynccontextmanager
    async def lifespan(app):
        runtime = runtime_factory()
        app.state.runtime = runtime
        try:
            runtime.start()
            yield
        finally:
            await asyncio.to_thread(runtime.close)
            del app.state.runtime

    app = FastAPI(title="Yaguarete LLM Proxy", version="1.0.0", lifespan=lifespan)
    app.include_router(create_router(lambda: app.state.runtime))
    return app


app = create_app()


if __name__ == "__main__":
    import os
    import uvicorn

    uvicorn.run(app, host=os.getenv("YAGUARETE_HOST", "127.0.0.1"), port=8001)
