import argparse

import pandas as pd

from rankoto import config
from rankoto.baselines import queries_of
from rankoto.compare import keyword_rankings
from rankoto.compare_rankers import method_rankings, prepare_variant, rankers_path
from rankoto.embed import VARIANTS, load_model
from rankoto.metrics import evaluate
from rankoto.rankers import load_rankers
from rankoto.rerank import candidate_features, fused_candidates, query_scores

KEYWORD = "none"
SPLITS = ("validation", "test")


def locale_rankings(
    models: dict, locale: str, queries: dict[int, str], products: pd.DataFrame
) -> dict[tuple[str, str], dict[int, list[str]]]:
    rankings = {
        (method, KEYWORD): ranked
        for method, ranked in keyword_rankings(locale, queries, products).items()
    }
    for variant, model in models.items():
        rankers = load_rankers(rankers_path(variant, locale))
        index, query_vectors = prepare_variant(variant, model, locale, products, queries)
        candidates = fused_candidates(model, index, index.product_ids, queries)
        features = candidate_features(index, queries, query_vectors, candidates)
        ranked = method_rankings(model, index, queries, candidates, features, rankers)
        rankings |= {(method, variant): lists for method, lists in ranked.items()}
    return rankings


def compare(split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    catalogue = pd.read_parquet(config.CATALOGUE_PATH)
    judgements = pd.read_parquet(config.JUDGEMENTS_PATH)
    judgements = judgements[judgements["split"] == split]
    models = {variant: load_model(variant) for variant in VARIANTS}

    rows, per_query = [], []
    for locale in config.LOCALES:
        judged = judgements[judgements["product_locale"] == locale]
        products = catalogue[catalogue["product_locale"] == locale]
        rankings = locale_rankings(models, locale, queries_of(judged), products)
        for (method, variant), ranked in rankings.items():
            scores = evaluate(ranked, judged)
            rows.append({"locale": locale, "method": method, "model": variant, **scores})
        named = {f"{method}|{variant}": ranked for (method, variant), ranked in rankings.items()}
        per_query.append(query_scores(named, judged).assign(locale=locale))
        print(f"done: {locale}", flush=True)
    return pd.DataFrame(rows), pd.concat(per_query)


def main(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}. Choose one of {SPLITS}.")
    if split == "test" and config.TEST_COMPARISON_PATH.exists():
        raise FileExistsError(
            f"{config.TEST_COMPARISON_PATH} already exists. The test split is scored once."
        )

    table, per_query = compare(split)
    print(table.to_string(index=False, float_format="%.4f"))
    if split == "test":
        config.FINAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        table.to_csv(config.TEST_COMPARISON_PATH, index=False, float_format="%.4f")
        per_query.to_csv(config.TEST_QUERIES_PATH, index=False, float_format="%.4f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS, default="validation")
    main(parser.parse_args().split)
