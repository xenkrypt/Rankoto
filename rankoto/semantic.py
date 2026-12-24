from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from rankoto.embed import QUERY_PREFIX, encode


def build_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_index(vectors: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(build_index(vectors), str(path))


def search_index(
    index: faiss.IndexFlatIP,
    query_vectors: np.ndarray,
    product_ids: np.ndarray,
    k: int,
) -> list[list[str]]:
    _, positions = index.search(query_vectors, k)
    return [product_ids[row[row >= 0]].tolist() for row in positions]


def semantic_rankings(
    model: SentenceTransformer,
    queries: dict[int, str],
    vectors: np.ndarray,
    product_ids: np.ndarray,
    k: int,
) -> dict[int, list[str]]:
    query_vectors = encode(model, list(queries.values()), QUERY_PREFIX)
    found = search_index(build_index(vectors), query_vectors, product_ids, k)
    return dict(zip(queries, found))
