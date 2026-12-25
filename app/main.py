from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import embeddings, observability, reranking
from app.api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    embeddings.warm_up()  # takes a few seconds; better here than inside the first request
    reranking.warm_up()  # the same, for the model that re-orders search results
    yield
    observability.flush()  # send any traces still waiting before the server stops


app = FastAPI(title="Takeaway", lifespan=lifespan)
app.include_router(router)
