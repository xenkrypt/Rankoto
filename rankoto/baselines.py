import pandas as pd

from rankoto import config
from rankoto.metrics import evaluate
from rankoto.search import SCORERS, search_queries
from rankoto.text import tokenize


def queries_of(judgements: pd.DataFrame) -> dict[int, str]:
    unique = judgements.drop_duplicates("query_id")
    return dict(zip(unique["query_id"], unique["query"]))


def evaluate_locale(
    locale: str, judgements: pd.DataFrame, catalogue: pd.DataFrame
) -> list[dict]:
    products = catalogue[catalogue["product_locale"] == locale]
    documents = [tokenize(text, locale) for text in products["text"]]
    product_ids = products["product_id"].to_numpy()

    judgements = judgements[judgements["product_locale"] == locale]
    queries = queries_of(judgements)

    rows = []
    for method, build_scorer in SCORERS.items():
        rankings = search_queries(
            build_scorer(documents), queries, product_ids, locale, config.TOP_K
        )
        scores = evaluate(rankings, judgements)
        rows.append({"locale": locale, "method": method, **scores})
    return rows


def main() -> None:
    judgements = pd.read_parquet(config.JUDGEMENTS_PATH)
    catalogue = pd.read_parquet(config.CATALOGUE_PATH)
    validation = judgements[judgements["split"] == "validation"]

    results = pd.DataFrame(
        [
            row
            for locale in config.LOCALES
            for row in evaluate_locale(locale, validation, catalogue)
        ]
    )
    config.RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(config.BASELINE_RESULTS_PATH, index=False, float_format="%.4f")
    print(results.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
