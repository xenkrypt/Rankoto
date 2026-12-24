import pandas as pd

from rankoto import config
from rankoto.baselines import queries_of
from rankoto.compare import rank_all_methods
from rankoto.embed import (
    VARIANTS,
    embeddings_path,
    index_path,
    load_embeddings,
    load_model,
    model_id,
)
from rankoto.metrics import evaluate
from rankoto.semantic import save_index

METHODS = ["e5", "Fusion"]


def compare_variant(
    variant: str, judgements: pd.DataFrame, catalogue: pd.DataFrame
) -> list[dict]:
    model = load_model(variant)
    name = model_id(variant)
    rows = []
    for locale in config.LOCALES:
        judged = judgements[judgements["product_locale"] == locale]
        products = catalogue[catalogue["product_locale"] == locale]
        vectors = load_embeddings(embeddings_path(locale, variant), products, name)
        save_index(vectors, index_path(locale, variant))
        rankings = rank_all_methods(model, locale, queries_of(judged), products, vectors)
        for method in METHODS:
            scores = evaluate(rankings[method], judged)
            rows.append({"model": variant, "locale": locale, "method": method, **scores})
    return rows


def main() -> None:
    judgements = pd.read_parquet(config.JUDGEMENTS_PATH)
    catalogue = pd.read_parquet(
        config.CATALOGUE_PATH, columns=["product_locale", "product_id", "text"]
    )
    validation = judgements[judgements["split"] == "validation"]

    results = pd.DataFrame(
        [
            row
            for variant in VARIANTS
            for row in compare_variant(variant, validation, catalogue)
        ]
    ).sort_values(["locale", "method"], kind="stable", ascending=[False, False])
    config.RETRIEVAL_COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(config.RETRIEVAL_COMPARISON_PATH, index=False, float_format="%.4f")
    print(results.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
