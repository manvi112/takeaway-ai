from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import observability
from app.api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    observability.flush()  # send any traces still waiting before the server stops


app = FastAPI(title="Takeaway", lifespan=lifespan)
app.include_router(router)
