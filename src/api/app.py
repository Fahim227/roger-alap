from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


from src.api.routes.ask import router
from src.api.routes.ingest import ingest_router
from src.container import Container


def create_app(container: Container | None = None) -> FastAPI:

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # ---- runs ONCE before the first request ----
        app.state.container = container or Container()
        _ = app.state.container.query_service      # warm-up: load model now, not on 1st request
        _ = app.state.container.ingestion_service      # warm-up: load model now, not on 1st request

        # log.info("roger-alap API ready")

        yield                                       # ← server runs here, handling requests

        # ---- runs ONCE on shutdown ----
        # log.info("Shutting down")

    app = FastAPI(title="roger-alap", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    app.include_router(ingest_router)
    # ... CORS, error handlers
    return app