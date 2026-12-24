from collections.abc import Callable
from functools import partial

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker
from sentence_transformers import SentenceTransformer
from sklearn.base import BaseEstimator

from rankoto import config
from rankoto.baselines import queries_of
from rankoto.embed import (
    QUERY_PREFIX,
    embeddings_path,
    encode,
    load_embeddings,
    load_model,
)
from rankoto.features import (
    FEATURE_NAMES,
    FeatureIndex,
    build_feature_index,
    pair_features,
)
from rankoto.fusion import fuse_rankings
from rankoto.metrics import evaluate, labels_by_query, ndcg_at_k
from rankoto.rankers import (
    build_rankers,
    exact_probability,
    load_train_and_validation,
    rank_by_scores,
    train_lambdamart,
    train_ranker,
)
from rankoto.search import search_queries
from rankoto.semantic import semantic_rankings

Scorers = dict[str, Callable[[np.ndarray], np.ndarray]]


def fused_candidates(
    model: SentenceTransformer,
    index: FeatureIndex,
    product_ids: np.ndarray,
    queries: dict[int, str],
) -> dict[int, list[str]]:
    keyword = search_queries(
        index.bm25.get_scores, queries, product_ids, index.locale, config.TOP_K
    )
    semantic = semantic_rankings(model, queries, index.vectors, product_ids, config.TOP_K)
    return fuse_rankings(keyword, semantic)


def candidate_features(
    index: FeatureIndex,
    queries: dict[int, str],
    query_vectors: dict[int, np.ndarray],
    candidates: dict[int, list[str]],
) -> dict[int, np.ndarray]:
    return {
        query_id: pair_features(index, queries[query_id], query_vectors[query_id], ids)
        for query_id, ids in candidates.items()
    }


def rerank(
    candidates: dict[int, list[str]],
    features: dict[int, np.ndarray],
    scorers: Scorers,
) -> dict[str, dict[int, list[str]]]:
    return {
        name: {
            query_id: rank_by_scores(score(features[query_id]), ids)
            for query_id, ids in candidates.items()
        }
        for name, score in scorers.items()
    }


def reranked_ndcg(
    candidates: dict[int, list[str]],
    features: dict[int, np.ndarray],
    judgements: pd.DataFrame,
) -> Callable[[LGBMRanker], float]:
    def score(model: LGBMRanker) -> float:
        ranked = rerank(candidates, features, {"ranker": model.predict})["ranker"]
        return evaluate(ranked, judgements)[f"ndcg@{config.NDCG_K}"]

    return score


def query_scores(
    rankings: dict[str, dict[int, list[str]]], judgements: pd.DataFrame
) -> pd.DataFrame:
    queries = queries_of(judgements)
    return pd.DataFrame(
        [
            {"query_id": query_id, "query": queries[query_id]}
            | {name: ndcg_at_k(ranked[query_id], labels) for name, ranked in rankings.items()}
            for query_id, labels in labels_by_query(judgements).items()
        ]
    )


def feature_importance(
    rankers: dict[str, BaseEstimator], lambdamart: LGBMRanker
) -> pd.DataFrame:
    gains = lambdamart.booster_.feature_importance(importance_type="gain")
    return pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "logistic_coefficient": rankers["LogisticRegression"][-1].coef_[0],
            "forest_importance": rankers["RandomForest"].feature_importances_,
            "lambdamart_gain_share": gains / gains.sum(),
        }
    )


def train_rankers(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    selection_score: Callable[[LGBMRanker], float],
) -> tuple[dict[str, BaseEstimator], pd.DataFrame, pd.DataFrame]:
    rankers = {
        name: train_ranker(ranker, train) for name, ranker in build_rankers().items()
    }
    lambdamart, trials = train_lambdamart(train, validation, selection_score)
    importance = feature_importance(rankers, lambdamart)
    return rankers | {"LambdaMART": lambdamart}, importance, trials


def scorers_of(rankers: dict[str, BaseEstimator]) -> Scorers:
    return {
        name: ranker.predict
        if isinstance(ranker, LGBMRanker)
        else partial(exact_probability, ranker)
        for name, ranker in rankers.items()
    }


def main() -> None:
    catalogue = pd.read_parquet(config.CATALOGUE_PATH)
    judgements = pd.read_parquet(config.JUDGEMENTS_PATH)
    validation = judgements[judgements["split"] == "validation"]
    model = load_model()

    rows, importances, per_query, settings = [], [], [], []
    for locale in config.LOCALES:
        products = catalogue[catalogue["product_locale"] == locale]
        product_ids = products["product_id"].to_numpy()
        vectors = load_embeddings(embeddings_path(locale), products)
        index = build_feature_index(locale, products, vectors)

        judged = validation[validation["product_locale"] == locale]
        queries = queries_of(judged)
        encoded = encode(model, list(queries.values()), QUERY_PREFIX)
        candidates = fused_candidates(model, index, product_ids, queries)

        features = candidate_features(index, queries, dict(zip(queries, encoded)), candidates)
        rankers, importance, trials = train_rankers(
            *load_train_and_validation(locale), reranked_ndcg(candidates, features, judged)
        )
        rankings = {"Fusion": candidates} | rerank(candidates, features, scorers_of(rankers))
        settings.append(trials.assign(locale=locale))

        for method, ranked in rankings.items():
            rows.append({"locale": locale, "method": method, **evaluate(ranked, judged)})
        importances.append(importance.assign(locale=locale))
        per_query.append(query_scores(rankings, judged).assign(locale=locale))

    config.RANKING_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    importances = pd.concat(importances)
    results.to_csv(config.RERANKING_PATH, index=False, float_format="%.4f")
    importances.to_csv(config.IMPORTANCE_PATH, index=False, float_format="%.4f")
    pd.concat(per_query).to_csv(config.QUERY_SCORES_PATH, index=False, float_format="%.4f")
    pd.concat(settings).to_csv(config.LAMBDAMART_TRIALS_PATH, index=False, float_format="%.4f")
    print(results.to_string(index=False, float_format="%.4f"))
    print()
    print(importances.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
