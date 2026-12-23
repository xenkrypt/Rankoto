from rankoto import config


def rrf_scores(rankings: list[list[str]], k: int) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, product_id in enumerate(ranking, 1):
            scores[product_id] = scores.get(product_id, 0.0) + 1 / (k + rank)
    return scores


def reciprocal_rank_fusion(rankings: list[list[str]], k: int, top_n: int) -> list[str]:
    scores = rrf_scores(rankings, k)
    return sorted(scores, key=lambda product_id: (-scores[product_id], product_id))[:top_n]


def fuse_rankings(
    first: dict[int, list[str]], second: dict[int, list[str]]
) -> dict[int, list[str]]:
    if first.keys() != second.keys():
        raise ValueError("The two methods ranked different queries.")
    return {
        query_id: reciprocal_rank_fusion(
            [ranking, second[query_id]], config.RRF_K, config.TOP_K
        )
        for query_id, ranking in first.items()
    }
