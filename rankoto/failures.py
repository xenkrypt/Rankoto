import pandas as pd

from rankoto import config
from rankoto.embed import load_model
from rankoto.metrics import RELEVANT_LABELS, labels_by_query
from rankoto.pipeline import Searcher, load_searcher, run_query

SCORE_COLUMN = f"{config.SERVED_METHOD}|{config.SERVED_VARIANT}"
SHOWN_RESULTS = 5
TITLE_LENGTH = 90


def worst_queries(scores: pd.DataFrame, locale: str) -> pd.DataFrame:
    rows = scores[scores["locale"] == locale]
    shuffled = rows.sample(frac=1, random_state=config.SEED)
    return shuffled.sort_values(SCORE_COLUMN, kind="stable").head(config.FAILURES_PER_LOCALE)


def describe(
    searcher: Searcher,
    query: str,
    score: float,
    labels: dict[str, str],
    titles: dict[str, str],
) -> list[str]:
    run = run_query(searcher, query)
    relevant = [product_id for product_id, label in labels.items() if label in RELEVANT_LABELS]
    found = set(relevant) & set(run.rankings["Fusion"])

    def line(product_id: str) -> str:
        label = labels.get(product_id, "unlabelled")
        return f"  - [{label}] {titles[product_id][:TITLE_LENGTH]}"

    return [
        f"## `{query}` (NDCG@10 {score:.2f}, {len(found)} of {len(relevant)} E/S in top 50)",
        "Returned:",
        *[line(product_id) for product_id in run.rankings[config.SERVED_METHOD][:SHOWN_RESULTS]],
        "Labelled E or S:",
        *[line(product_id) for product_id in relevant[:SHOWN_RESULTS]],
        "",
    ]


def main() -> None:
    catalogue = pd.read_parquet(config.CATALOGUE_PATH)
    judgements = pd.read_parquet(config.JUDGEMENTS_PATH)
    test = judgements[judgements["split"] == "test"]
    scores = pd.read_csv(config.TEST_QUERIES_PATH)
    model = load_model(config.SERVED_VARIANT).to("cpu")

    lines = []
    for locale in config.LOCALES:
        products = catalogue[catalogue["product_locale"] == locale]
        searcher = load_searcher(config.SERVED_VARIANT, model, locale, products)
        titles = dict(zip(products["product_id"], products["product_title"].fillna("")))
        labels_of = labels_by_query(test[test["product_locale"] == locale])
        column = scores.loc[scores["locale"] == locale, SCORE_COLUMN]
        lines.append(f"# {locale}: {(column == 0).sum()} of {len(column)} test queries score 0\n")
        for row in worst_queries(scores, locale).to_dict("records"):
            lines += describe(
                searcher, row["query"], row[SCORE_COLUMN], labels_of[row["query_id"]], titles
            )

    config.FAILURE_CASES_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved {config.FAILURE_CASES_PATH}")


if __name__ == "__main__":
    main()
