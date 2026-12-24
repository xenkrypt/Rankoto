import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sentence_transformers import SentenceTransformer

from rankoto import config
from rankoto.compare_rankers import rankers_path
from rankoto.embed import (
    QUERY_PREFIX,
    embeddings_path,
    encode,
    load_embeddings,
    model_id,
)
from rankoto.features import FeatureIndex, build_feature_index, feature_matrix
from rankoto.fusion import reciprocal_rank_fusion, rrf_scores
from rankoto.rankers import load_rankers, rank_by_scores
from rankoto.rerank import Scorers, scorers_of
from rankoto.search import Scorer, tfidf_scorer, top_products
from rankoto.semantic import search_index
from rankoto.text import tokenize


@dataclass
class Searcher:
    index: FeatureIndex
    tfidf: Scorer | None
    model: SentenceTransformer
    scorers: Scorers


@dataclass
class QueryRun:
    rankings: dict[str, list[str]]
    milliseconds: dict[str, float]


def load_searcher(
    variant: str,
    model: SentenceTransformer,
    locale: str,
    products: pd.DataFrame,
    rankers: tuple[str, ...] | None = None,
    with_tfidf: bool = True,
) -> Searcher:
    vectors = load_embeddings(embeddings_path(locale, variant), products, model_id(variant))
    scorers = scorers_of(load_rankers(rankers_path(variant, locale)))
    tfidf = None
    if with_tfidf:
        tfidf = tfidf_scorer([tokenize(text, locale) for text in products["text"]])
    return Searcher(
        index=build_feature_index(locale, products, vectors),
        tfidf=tfidf,
        model=model,
        scorers={name: scorers[name] for name in rankers or scorers},
    )


def timed(call: Callable[[], Any]) -> tuple[Any, float]:
    start = time.perf_counter()
    value = call()
    return value, (time.perf_counter() - start) * 1000


def run_query(searcher: Searcher, query: str) -> QueryRun:
    index = searcher.index

    def tfidf() -> list[str]:
        tokens = tokenize(query, index.locale)
        return top_products(searcher.tfidf(tokens), index.product_ids, config.TOP_K)

    def keyword():
        tokens = tokenize(query, index.locale)
        scores = index.bm25.get_scores(tokens)
        return tokens, scores, top_products(scores, index.product_ids, config.TOP_K)

    def semantic():
        vector = encode(searcher.model, [query], QUERY_PREFIX)
        found = search_index(index.semantic, vector, index.product_ids, config.TOP_K)
        return vector[0], found[0]

    (tokens, keyword_scores, keyword_ranked), keyword_ms = timed(keyword)
    (vector, semantic_ranked), semantic_ms = timed(semantic)
    candidates, fusion_ms = timed(
        lambda: reciprocal_rank_fusion(
            [keyword_ranked, semantic_ranked], config.RRF_K, config.TOP_K
        )
    )
    features, features_ms = timed(
        lambda: feature_matrix(
            index,
            tokens,
            vector,
            candidates,
            keyword_scores,
            rrf_scores([keyword_ranked, semantic_ranked], config.RRF_K),
        )
    )

    run = QueryRun(
        rankings={"BM25": keyword_ranked, "e5": semantic_ranked, "Fusion": candidates},
        milliseconds={
            "BM25": keyword_ms,
            "e5": semantic_ms,
            "Fusion": keyword_ms + semantic_ms + fusion_ms,
        },
    )
    if searcher.tfidf is not None:
        run.rankings["TF-IDF"], run.milliseconds["TF-IDF"] = timed(tfidf)
    for name, score in searcher.scorers.items():
        ranked, ranker_ms = timed(lambda: rank_by_scores(score(features), candidates))
        run.rankings[name] = ranked
        run.milliseconds[name] = run.milliseconds["Fusion"] + features_ms + ranker_ms
    return run
