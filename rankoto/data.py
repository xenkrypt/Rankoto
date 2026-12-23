from pathlib import Path

import pandas as pd

from rankoto import config

EXAMPLE_COLUMNS = [
    "query_id",
    "query",
    "product_id",
    "product_locale",
    "esci_label",
    "small_version",
    "split",
]
PRODUCT_COLUMNS = [
    "product_id",
    "product_locale",
    "product_title",
    "product_brand",
    "product_description",
]


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Download it from {config.DATA_URL}{path.name} "
            f"and save it in {path.parent}."
        )


def read_examples(path: Path = config.EXAMPLES_PATH) -> pd.DataFrame:
    require_file(path)
    return pd.read_parquet(path, columns=EXAMPLE_COLUMNS)


def read_products(path: Path, locales: tuple[str, ...]) -> pd.DataFrame:
    require_file(path)
    return pd.read_parquet(
        path,
        columns=PRODUCT_COLUMNS,
        filters=[("product_locale", "in", list(locales))],
    )


def filter_examples(
    examples: pd.DataFrame, locales: tuple[str, ...]
) -> pd.DataFrame:
    wanted = (examples["small_version"] == 1) & examples["product_locale"].isin(locales)
    return examples[wanted].reset_index(drop=True)


def join_products(examples: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    joined = examples.merge(
        products,
        on=["product_locale", "product_id"],
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    missing = int((joined["_merge"] == "left_only").sum())
    if missing:
        raise ValueError(
            f"{missing} labelled rows have no product. "
            "Check that both data files downloaded completely."
        )
    return joined.drop(columns="_merge")


def load_joined() -> pd.DataFrame:
    examples = filter_examples(read_examples(), config.LOCALES)
    products = read_products(config.PRODUCTS_PATH, config.LOCALES)
    return join_products(examples, products)


def main() -> None:
    joined = load_joined()
    by_locale = joined.groupby("product_locale")
    print(
        by_locale.agg(
            judgements=("query_id", "size"),
            queries=("query_id", "nunique"),
            products=("product_id", "nunique"),
        )
    )
    print("\nJudgements per label")
    print(pd.crosstab(joined["product_locale"], joined["esci_label"]))
    print("\nQueries per ESCI split")
    print(by_locale.apply(lambda rows: rows.groupby("split")["query_id"].nunique()))
    print("\nEmpty product fields, as a share of judgements")
    text_fields = ["product_title", "product_brand", "product_description"]
    empty = joined[text_fields].isna() | (joined[text_fields] == "")
    print(empty.groupby(joined["product_locale"]).mean().round(3))


if __name__ == "__main__":
    main()
