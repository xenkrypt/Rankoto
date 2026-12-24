import pickle

import numpy as np
import pandas as pd

from rankoto import config
from rankoto.baselines import queries_of
from rankoto.compare_rankers import rankers_path
from rankoto.embed import index_path, load_model
from rankoto.metrics import evaluate
from rankoto.pipeline import Searcher, load_searcher, run_query
from rankoto.rankers import load_rankers


def latency_rows(searcher: Searcher, judgements: pd.DataFrame) -> list[dict]:
    queries = queries_of(judgements)
    for query in list(queries.values())[: config.WARMUP_QUERIES]:
        run_query(searcher, query)
    runs = {query_id: run_query(searcher, query) for query_id, query in queries.items()}

    rows = []
    for method in next(iter(runs.values())).rankings:
        times = [run.milliseconds[method] for run in runs.values()]
        scores = evaluate(
            {query_id: run.rankings[method] for query_id, run in runs.items()}, judgements
        )
        rows.append(
            {
                "locale": searcher.index.locale,
                "method": method,
                "queries": len(times),
                "p50_ms": np.percentile(times, 50),
                f"p{config.LATENCY_PERCENTILE}_ms": np.percentile(
                    times, config.LATENCY_PERCENTILE
                ),
                f"ndcg@{config.NDCG_K}": scores[f"ndcg@{config.NDCG_K}"],
            }
        )
    return rows


def size_rows(searcher: Searcher) -> list[dict]:
    locale = searcher.index.locale
    path = index_path(locale, config.SERVED_VARIANT)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run `python -m rankoto.compare_finetuned` first.")
    ranker = load_rankers(rankers_path(config.SERVED_VARIANT, locale))[config.SERVED_METHOD]
    sizes = {
        "e5 FAISS index": path.stat().st_size,
        "BM25 index": len(pickle.dumps(searcher.index.bm25)),
        f"{config.SERVED_METHOD} model": len(pickle.dumps(ranker)),
    }
    products = len(searcher.index.product_ids)
    return [
        {"locale": locale, "part": part, "products": products, "megabytes": size / 1e6}
        for part, size in sizes.items()
    ]


def main() -> None:
    catalogue = pd.read_parquet(config.CATALOGUE_PATH)
    judgements = pd.read_parquet(config.JUDGEMENTS_PATH)
    validation = judgements[judgements["split"] == "validation"]
    model = load_model(config.SERVED_VARIANT).to("cpu")

    latencies, sizes = [], []
    for locale in config.LOCALES:
        products = catalogue[catalogue["product_locale"] == locale]
        searcher = load_searcher(config.SERVED_VARIANT, model, locale, products)
        judged = validation[validation["product_locale"] == locale]
        latencies += latency_rows(searcher, judged)
        sizes += size_rows(searcher)
        print(f"done: {locale}", flush=True)

    config.FINAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for rows, path in ((latencies, config.LATENCY_PATH), (sizes, config.INDEX_SIZE_PATH)):
        table = pd.DataFrame(rows)
        table.to_csv(path, index=False, float_format="%.4f")
        print(table.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
