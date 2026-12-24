from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, Query, Request
from pydantic import BaseModel, Field, StringConstraints

from rankoto import config
from rankoto.service import METHODS, Hit, hits, load_engine, load_serving_model, search

Locale = Literal["us", "jp"]
Method = Literal["bm25", "e5", "fusion", "lambdamart"]
QueryText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=config.MAX_QUERY_LENGTH
    ),
]


class SearchRequest(BaseModel):
    q: QueryText
    locale: Locale = "us"
    method: Method = "lambdamart"
    top_k: int = Field(config.DEFAULT_RESULTS, ge=1, le=config.TOP_K)


class SearchResponse(BaseModel):
    query: str
    locale: Locale
    method: Method
    ranking_ms: float
    results: list[Hit]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    model = load_serving_model()
    app.state.engines = {locale: load_engine(model, locale) for locale in config.LOCALES}
    yield


app = FastAPI(title="Rankoto", lifespan=lifespan)


@app.get("/search")
def search_products(
    request: Request, params: Annotated[SearchRequest, Query()]
) -> SearchResponse:
    engine = request.app.state.engines[params.locale]
    run = search(engine, params.q)
    name = METHODS[params.method]
    return SearchResponse(
        query=params.q,
        locale=params.locale,
        method=params.method,
        ranking_ms=round(run.milliseconds[name], 1),
        results=hits(engine, run.rankings[name], params.top_k),
    )
