import numpy as np
import pandas as pd

from rankoto import config
from rankoto.data import load_joined
from rankoto.text import TEXT_FIELDS, build_product_text

JUDGEMENT_COLUMNS = [
    "query_id",
    "query",
    "product_id",
    "product_locale",
    "esci_label",
    "split",
]
SPLIT_ORDER = ["train", "validation", "test"]


def sample_queries(
    judgements: pd.DataFrame, target_products: int, rng: np.random.Generator
) -> pd.DataFrame:
    products_of = judgements.groupby("query_id")["product_id"].apply(list)
    chosen: list[int] = []
    products: set[str] = set()
    for query_id in rng.permutation(products_of.index.to_numpy()):
        chosen.append(query_id)
        products.update(products_of[query_id])
        if len(products) >= target_products:
            break
    return judgements[judgements["query_id"].isin(chosen)]


def add_validation_split(
    judgements: pd.DataFrame, share: float, rng: np.random.Generator
) -> pd.DataFrame:
    is_train = judgements["split"] == "train"
    train_queries = np.sort(judgements.loc[is_train, "query_id"].unique())
    chosen = rng.choice(train_queries, round(len(train_queries) * share), replace=False)
    result = judgements.copy()
    result.loc[result["query_id"].isin(chosen), "split"] = "validation"
    return result


def build_catalogue(judgements: pd.DataFrame) -> pd.DataFrame:
    keys = ["product_locale", "product_id"]
    catalogue = judgements.drop_duplicates(keys)[keys + TEXT_FIELDS]
    catalogue = catalogue.reset_index(drop=True)
    catalogue["text"] = build_product_text(catalogue)
    return catalogue


def sample_and_split(joined: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for locale in config.LOCALES:
        rng = np.random.default_rng(config.SEED)
        rows = joined[joined["product_locale"] == locale]
        sampled = sample_queries(rows, config.PRODUCTS_PER_LOCALE, rng)
        parts.append(add_validation_split(sampled, config.VALIDATION_SHARE, rng))
    return pd.concat(parts, ignore_index=True)


def count_by_split(judgements: pd.DataFrame) -> pd.DataFrame:
    counts = judgements.groupby(["product_locale", "split"]).agg(
        queries=("query_id", "nunique"),
        judgements=("query_id", "size"),
        judged_products=("product_id", "nunique"),
    )
    return counts.reindex(SPLIT_ORDER, level="split").reset_index()


def main() -> None:
    sampled = sample_and_split(load_joined())
    judgements = sampled[JUDGEMENT_COLUMNS]
    catalogue = build_catalogue(sampled)

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    judgements.to_parquet(config.JUDGEMENTS_PATH, index=False)
    catalogue.to_parquet(config.CATALOGUE_PATH, index=False)

    counts = count_by_split(judgements)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    counts.to_csv(config.COUNTS_PATH, index=False)

    print(counts.to_string(index=False))
    print("\nCatalogue products per locale")
    print(catalogue["product_locale"].value_counts().to_string())


if __name__ == "__main__":
    main()
