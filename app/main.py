from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import observability
from app.api.routes import router
from app.db import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield
    observability.flush()  # send any traces still waiting before the server stops


app = FastAPI(title="Takeaway", lifespan=lifespan)
app.include_router(router)
