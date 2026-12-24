from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.base import BaseEstimator

from rankoto import config
from rankoto.baselines import queries_of
from rankoto.embed import (
    QUERY_PREFIX,
    VARIANTS,
    embeddings_path,
    encode,
    load_embeddings,
    load_model,
    model_id,
)
from rankoto.features import FeatureIndex, build_feature_index, feature_table
from rankoto.finetune_data import split_train_queries
from rankoto.metrics import evaluate
from rankoto.rankers import save_rankers
from rankoto.rerank import (
    candidate_features,
    fused_candidates,
    query_scores,
    rerank,
    reranked_ndcg,
    scorers_of,
    train_rankers,
)
from rankoto.semantic import semantic_rankings

TABLE_KEYS = ["locale", "method", "queries"]


def ranker_judgements(judgements: pd.DataFrame) -> pd.DataFrame:
    _, ranker = split_train_queries(judgements)
    train = (judgements["split"] == "train") & judgements["query_id"].isin(ranker)
    return judgements[train | (judgements["split"] == "validation")]


def rankers_path(variant: str, locale: str) -> Path:
    return config.RANKER_MODELS_DIR / variant / f"{locale}.pkl"


def prepare_variant(
    variant: str,
    model: SentenceTransformer,
    locale: str,
    products: pd.DataFrame,
    queries: dict[int, str],
) -> tuple[FeatureIndex, dict[int, np.ndarray]]:
    vectors = load_embeddings(
        embeddings_path(locale, variant), products, model_id(variant)
    )
    index = build_feature_index(locale, products, vectors)
    encoded = encode(model, list(queries.values()), QUERY_PREFIX)
    return index, dict(zip(queries, encoded))


def method_rankings(
    model: SentenceTransformer,
    index: FeatureIndex,
    queries: dict[int, str],
    candidates: dict[int, list[str]],
    features: dict[int, np.ndarray],
    rankers: dict[str, BaseEstimator],
) -> dict[str, dict[int, list[str]]]:
    semantic = semantic_rankings(
        model, queries, index.vectors, index.product_ids, config.TOP_K
    )
    reranked = rerank(candidates, features, scorers_of(rankers))
    return {"e5": semantic, "Fusion": candidates} | reranked


def side_by_side(rows: list[dict]) -> pd.DataFrame:
    long = pd.DataFrame(rows)
    metrics = [f"ndcg@{config.NDCG_K}", f"recall@{config.RECALL_K}"]
    order = long[TABLE_KEYS].drop_duplicates()
    parts = [
        long[long["model"] == variant].set_index(TABLE_KEYS)[metric].rename(f"{metric}_{variant}")
        for metric in metrics
        for variant in VARIANTS
    ]
    return order.join(pd.concat(parts, axis=1), on=TABLE_KEYS).reset_index(drop=True)


def main() -> None:
    catalogue = pd.read_parquet(config.CATALOGUE_PATH)
    judgements = ranker_judgements(pd.read_parquet(config.JUDGEMENTS_PATH))

    rows, per_query, importances, settings = [], [], [], []
    for variant in VARIANTS:
        model = load_model(variant)
        for locale in config.LOCALES:
            judged = judgements[judgements["product_locale"] == locale]
            products = catalogue[catalogue["product_locale"] == locale]
            index, query_vectors = prepare_variant(
                variant, model, locale, products, queries_of(judged)
            )
            held = judged[judged["split"] == "validation"]
            queries = queries_of(held)
            candidates = fused_candidates(model, index, index.product_ids, queries)
            features = candidate_features(index, queries, query_vectors, candidates)
            table = feature_table(index, judged, query_vectors)
            rankers, importance, trials = train_rankers(
                table[table["split"] == "train"],
                table[table["split"] == "validation"],
                reranked_ndcg(candidates, features, held),
            )
            save_rankers(rankers, rankers_path(variant, locale))
            rankings = method_rankings(model, index, queries, candidates, features, rankers)
            for method, ranked in rankings.items():
                scores = evaluate(ranked, held)
                rows.append({"locale": locale, "model": variant, "method": method, **scores})
            per_query.append(
                query_scores(rankings, held).assign(locale=locale, model=variant)
            )
            importances.append(importance.assign(locale=locale, model=variant))
            settings.append(trials.assign(locale=locale, model=variant))
            print(f"done: {variant} {locale}", flush=True)

    table = side_by_side(rows).sort_values("locale", ascending=False, kind="stable")
    config.FINETUNED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.RANKERS_COMPARISON_PATH, index=False, float_format="%.4f")
    pd.concat(per_query).to_csv(config.RANKERS_QUERIES_PATH, index=False, float_format="%.4f")
    pd.concat(importances).to_csv(config.RANKERS_IMPORTANCE_PATH, index=False, float_format="%.4f")
    pd.concat(settings).to_csv(config.RANKERS_SETTINGS_PATH, index=False, float_format="%.4f")
    print(table.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
