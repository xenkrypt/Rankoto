from dataclasses import dataclass
from threading import Lock

import pandas as pd
from sentence_transformers import SentenceTransformer

from rankoto import config
from rankoto.embed import load_model
from rankoto.pipeline import QueryRun, Searcher, load_searcher, run_query

METHODS = {"bm25": "BM25", "e5": "e5", "fusion": "Fusion", "lambdamart": "LambdaMART"}
LOCK = Lock()


@dataclass
class Engine:
    searcher: Searcher
    titles: dict[str, str]
    brands: dict[str, str]


@dataclass
class Hit:
    rank: int
    product_id: str
    title: str
    brand: str


def load_serving_model() -> SentenceTransformer:
    return load_model(config.SERVED_VARIANT).to("cpu")


def load_engine(model: SentenceTransformer, locale: str) -> Engine:
    if not config.CATALOGUE_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {config.CATALOGUE_PATH}. Run `python -m rankoto.prepare` first."
        )
    products = pd.read_parquet(
        config.CATALOGUE_PATH, filters=[("product_locale", "==", locale)]
    )
    searcher = load_searcher(
        config.SERVED_VARIANT,
        model,
        locale,
        products,
        rankers=(config.SERVED_METHOD,),
        with_tfidf=False,
    )
    run_query(searcher, "warm up")
    ids = products["product_id"]
    return Engine(
        searcher=searcher,
        titles=dict(zip(ids, products["product_title"].fillna(""))),
        brands=dict(zip(ids, products["product_brand"].fillna(""))),
    )


def search(engine: Engine, query: str) -> QueryRun:
    with LOCK:
        return run_query(engine.searcher, query)


def hits(engine: Engine, product_ids: list[str], top_k: int) -> list[Hit]:
    return [
        Hit(rank, product_id, engine.titles[product_id], engine.brands[product_id])
        for rank, product_id in enumerate(product_ids[:top_k], 1)
    ]
