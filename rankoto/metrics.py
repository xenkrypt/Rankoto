from math import log2
from statistics import fmean

import pandas as pd

from rankoto import config

LABEL_GAINS = {"E": 3, "S": 2, "C": 1, "I": 0}
RELEVANT_LABELS = {"E", "S"}


def check_no_repeats(ranked_ids: list[str]) -> None:
    if len(set(ranked_ids)) != len(ranked_ids):
        raise ValueError("A product is repeated in the ranking.")


def dcg(gains: list[int]) -> float:
    return sum(gain / log2(position + 1) for position, gain in enumerate(gains, 1))


def ndcg_at_k(
    ranked_ids: list[str], labels: dict[str, str], k: int = config.NDCG_K
) -> float:
    check_no_repeats(ranked_ids)
    gains = [
        LABEL_GAINS[labels[product_id]] if product_id in labels else 0
        for product_id in ranked_ids[:k]
    ]
    ideal = sorted((LABEL_GAINS[label] for label in labels.values()), reverse=True)
    best = dcg(ideal[:k])
    return dcg(gains) / best if best else 0.0


def recall_at_k(
    ranked_ids: list[str], labels: dict[str, str], k: int = config.RECALL_K
) -> float | None:
    check_no_repeats(ranked_ids)
    relevant = {
        product_id
        for product_id, label in labels.items()
        if label in RELEVANT_LABELS
    }
    if not relevant:
        return None
    return len(relevant.intersection(ranked_ids[:k])) / len(relevant)


def labels_by_query(judgements: pd.DataFrame) -> dict[int, dict[str, str]]:
    return {
        query_id: dict(zip(rows["product_id"], rows["esci_label"]))
        for query_id, rows in judgements.groupby("query_id")
    }


def evaluate(
    rankings: dict[int, list[str]], judgements: pd.DataFrame
) -> dict[str, float]:
    labels_of = labels_by_query(judgements)
    missing = labels_of.keys() - rankings.keys()
    if missing:
        raise ValueError(
            f"{len(missing)} queries have no ranking, such as query_id {min(missing)}."
        )

    ndcgs = [ndcg_at_k(rankings[q], labels) for q, labels in labels_of.items()]
    recalls = [recall_at_k(rankings[q], labels) for q, labels in labels_of.items()]
    scored = [recall for recall in recalls if recall is not None]
    return {
        "queries": len(labels_of),
        f"ndcg@{config.NDCG_K}": fmean(ndcgs),
        f"recall@{config.RECALL_K}": fmean(scored) if scored else float("nan"),
        "recall_skipped": len(recalls) - len(scored),
    }
