from collections.abc import Callable

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from rankoto.text import tokenize

Scorer = Callable[[list[str]], np.ndarray]


def keep_tokens(tokens: list[str]) -> list[str]:
    return tokens


def tfidf_scorer(documents: list[list[str]]) -> Scorer:
    vectorizer = TfidfVectorizer(analyzer=keep_tokens)
    matrix = vectorizer.fit_transform(documents)

    def score(query: list[str]) -> np.ndarray:
        return (matrix @ vectorizer.transform([query]).T).toarray().ravel()

    return score


def bm25_scorer(documents: list[list[str]]) -> Scorer:
    return BM25Okapi(documents).get_scores


SCORERS = {"TF-IDF": tfidf_scorer, "BM25": bm25_scorer}


def top_products(scores: np.ndarray, product_ids: np.ndarray, k: int) -> list[str]:
    best = np.argsort(-scores, kind="stable")[:k]
    return product_ids[best[scores[best] > 0]].tolist()


def search_queries(
    score: Scorer,
    queries: dict[int, str],
    product_ids: np.ndarray,
    locale: str,
    k: int,
) -> dict[int, list[str]]:
    return {
        query_id: top_products(score(tokenize(query, locale)), product_ids, k)
        for query_id, query in queries.items()
    }
