import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from rankoto import config
from rankoto.baselines import queries_of
from rankoto.embed import embeddings_path, load_embeddings, load_model
from rankoto.fusion import fuse_rankings
from rankoto.metrics import evaluate
from rankoto.search import SCORERS, search_queries
from rankoto.semantic import semantic_rankings
from rankoto.text import tokenize


def keyword_rankings(
    locale: str, queries: dict[int, str], products: pd.DataFrame
) -> dict[str, dict[int, list[str]]]:
    product_ids = products["product_id"].to_numpy()
    documents = [tokenize(text, locale) for text in products["text"]]
    return {
        method: search_queries(
            build_scorer(documents), queries, product_ids, locale, config.TOP_K
        )
        for method, build_scorer in SCORERS.items()
    }


def rank_all_methods(
    model: SentenceTransformer,
    locale: str,
    queries: dict[int, str],
    products: pd.DataFrame,
    vectors: np.ndarray,
) -> dict[str, dict[int, list[str]]]:
    product_ids = products["product_id"].to_numpy()
    rankings = keyword_rankings(locale, queries, products)
    rankings["e5"] = semantic_rankings(model, queries, vectors, product_ids, config.TOP_K)
    rankings["Fusion"] = fuse_rankings(rankings["BM25"], rankings["e5"])
    return rankings


def main() -> None:
    judgements = pd.read_parquet(config.JUDGEMENTS_PATH)
    catalogue = pd.read_parquet(
        config.CATALOGUE_PATH, columns=["product_locale", "product_id", "text"]
    )
    validation = judgements[judgements["split"] == "validation"]
    model = load_model()

    rows = []
    for locale in config.LOCALES:
        judged = validation[validation["product_locale"] == locale]
        products = catalogue[catalogue["product_locale"] == locale]
        vectors = load_embeddings(embeddings_path(locale), products)
        rankings = rank_all_methods(model, locale, queries_of(judged), products, vectors)
        for method, ranked in rankings.items():
            scores = evaluate(ranked, judged)
            rows.append({"locale": locale, "method": method, **scores})

    results = pd.DataFrame(rows)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(config.COMPARISON_PATH, index=False, float_format="%.4f")
    print(results.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
