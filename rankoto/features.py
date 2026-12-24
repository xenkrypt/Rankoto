import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from rankoto import config
from rankoto.baselines import queries_of
from rankoto.embed import (
    QUERY_PREFIX,
    embeddings_path,
    encode,
    load_embeddings,
    load_model,
)
from rankoto.fusion import rrf_scores
from rankoto.search import top_products
from rankoto.semantic import build_index, search_index
from rankoto.text import clean_text, tokenize

FEATURE_NAMES = [
    "bm25",
    "e5_similarity",
    "brand_match",
    "word_overlap",
    "title_length",
    "fusion_score",
]
TABLE_SPLITS = ["train", "validation"]
BRACKETS = re.compile(r"[()\[\]【】]")


@dataclass
class FeatureIndex:
    locale: str
    bm25: BM25Okapi
    vectors: np.ndarray
    product_ids: np.ndarray
    semantic: faiss.IndexFlatIP
    row_of: dict[str, int]
    titles: list[list[str]]
    brands: list[list[str]]


def brand_names(brand: str | None, locale: str) -> list[str]:
    text = unicodedata.normalize("NFKC", clean_text(brand))
    names = ["".join(tokenize(part, locale)) for part in BRACKETS.split(text)]
    return [name for name in names if name]


def word_runs(tokens: list[str]) -> set[str]:
    return {
        "".join(tokens[start:end])
        for start in range(len(tokens))
        for end in range(start + 1, len(tokens) + 1)
    }


def brand_match(query_tokens: list[str], names: list[str]) -> float:
    return float(not word_runs(query_tokens).isdisjoint(names))


def word_overlap(query_tokens: list[str], title_tokens: list[str]) -> float:
    query, title = set(query_tokens), set(title_tokens)
    either = query | title
    return len(query & title) / len(either) if either else 0.0


def build_feature_index(
    locale: str, products: pd.DataFrame, vectors: np.ndarray
) -> FeatureIndex:
    return FeatureIndex(
        locale=locale,
        bm25=BM25Okapi([tokenize(text, locale) for text in products["text"]]),
        vectors=vectors,
        product_ids=products["product_id"].to_numpy(),
        semantic=build_index(vectors),
        row_of={product_id: row for row, product_id in enumerate(products["product_id"])},
        titles=[tokenize(clean_text(title), locale) for title in products["product_title"]],
        brands=[brand_names(brand, locale) for brand in products["product_brand"]],
    )


def fusion_scores(
    index: FeatureIndex, keyword_scores: np.ndarray, query_vector: np.ndarray
) -> dict[str, float]:
    keyword = top_products(keyword_scores, index.product_ids, config.TOP_K)
    semantic = search_index(
        index.semantic, query_vector[None], index.product_ids, config.TOP_K
    )[0]
    return rrf_scores([keyword, semantic], config.RRF_K)


def pair_features(
    index: FeatureIndex, query: str, query_vector: np.ndarray, product_ids: list[str]
) -> np.ndarray:
    tokens = tokenize(query, index.locale)
    keyword_scores = index.bm25.get_scores(tokens)
    fused = fusion_scores(index, keyword_scores, query_vector)
    return feature_matrix(index, tokens, query_vector, product_ids, keyword_scores, fused)


def feature_matrix(
    index: FeatureIndex,
    tokens: list[str],
    query_vector: np.ndarray,
    product_ids: list[str],
    keyword_scores: np.ndarray,
    fused: dict[str, float],
) -> np.ndarray:
    rows = [index.row_of[product_id] for product_id in product_ids]
    columns = [
        keyword_scores[rows],
        index.vectors[rows] @ query_vector,
        [brand_match(tokens, index.brands[row]) for row in rows],
        [word_overlap(tokens, index.titles[row]) for row in rows],
        [len(index.titles[row]) for row in rows],
        [fused.get(product_id, 0.0) for product_id in product_ids],
    ]
    return np.column_stack(columns).astype(np.float64)


def feature_table(
    index: FeatureIndex,
    judgements: pd.DataFrame,
    query_vectors: dict[int, np.ndarray],
) -> pd.DataFrame:
    parts = []
    for query_id, rows in judgements.groupby("query_id"):
        values = pair_features(
            index,
            rows["query"].iloc[0],
            query_vectors[query_id],
            rows["product_id"].tolist(),
        )
        features = pd.DataFrame(values, columns=FEATURE_NAMES, index=rows.index)
        keys = rows[["query_id", "product_id", "esci_label", "split"]]
        parts.append(pd.concat([keys, features], axis=1))
    return pd.concat(parts, ignore_index=True)


def features_path(locale: str) -> Path:
    return config.FEATURES_DIR / f"features_{locale}.parquet"


def main() -> None:
    catalogue = pd.read_parquet(config.CATALOGUE_PATH)
    judgements = pd.read_parquet(config.JUDGEMENTS_PATH)
    judgements = judgements[judgements["split"].isin(TABLE_SPLITS)]
    model = load_model()

    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    for locale in config.LOCALES:
        products = catalogue[catalogue["product_locale"] == locale]
        vectors = load_embeddings(embeddings_path(locale), products)
        index = build_feature_index(locale, products, vectors)

        judged = judgements[judgements["product_locale"] == locale]
        queries = queries_of(judged)
        encoded = encode(model, list(queries.values()), QUERY_PREFIX)
        table = feature_table(index, judged, dict(zip(queries, encoded)))
        table.to_parquet(features_path(locale), index=False)

        print(f"\n{locale}: {len(table)} labelled pairs")
        print(table.groupby("split")["query_id"].agg(pairs="size", queries="nunique"))
        print("Mean of each feature by label")
        print(table.groupby("esci_label")[FEATURE_NAMES].mean().round(3).to_string())


if __name__ == "__main__":
    main()
