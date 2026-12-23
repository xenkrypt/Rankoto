import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from rankoto import config

PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "


def load_model() -> SentenceTransformer:
    return SentenceTransformer(config.E5_MODEL, token=False)


def encode(model: SentenceTransformer, texts: list[str], prefix: str) -> np.ndarray:
    vectors = model.encode(
        [prefix + text for text in texts],
        batch_size=config.E5_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(vectors, dtype=np.float32)
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3):
        raise ValueError(
            "The model returned vectors that are not unit length. Its download may be "
            "corrupted: delete it from the Hugging Face cache and run again."
        )
    return vectors


def encode_catalogue(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    parts = []
    for start in range(0, len(texts), config.E5_CHUNK_SIZE):
        began = time.perf_counter()
        chunk = texts[start : start + config.E5_CHUNK_SIZE]
        parts.append(encode(model, chunk, PASSAGE_PREFIX))
        time.sleep((time.perf_counter() - began) * config.PAUSE_RATIO)
        if len(parts) % 10 == 0:
            print(f"  {start + len(chunk)}/{len(texts)}", flush=True)
    return np.vstack(parts)


def count_truncated(tokenizer, texts: list[str], max_length: int) -> int:
    encoded = tokenizer([PASSAGE_PREFIX + text for text in texts], verbose=False)
    return sum(len(tokens) > max_length for tokens in encoded["input_ids"])


def embeddings_path(locale: str) -> Path:
    return config.EMBEDDINGS_DIR / f"catalogue_{locale}.npz"


def fingerprint(products: pd.DataFrame) -> str:
    digest = hashlib.sha256(f"{config.E5_MODEL}\0{PASSAGE_PREFIX}".encode())
    for product_id, text in zip(products["product_id"], products["text"]):
        digest.update(f"\0{product_id}\0{text}".encode("utf-8"))
    return digest.hexdigest()


def save_embeddings(path: Path, vectors: np.ndarray, products: pd.DataFrame) -> None:
    if len(vectors) != len(products):
        raise ValueError(f"{len(vectors)} vectors for {len(products)} products.")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        vectors=vectors,
        product_ids=products["product_id"].to_numpy(dtype=str),
        fingerprint=fingerprint(products),
    )


def is_current(path: Path, products: pd.DataFrame) -> bool:
    if not path.is_file():
        return False
    with np.load(path) as saved:
        return str(saved["fingerprint"]) == fingerprint(products)


def load_embeddings(path: Path, products: pd.DataFrame) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run `python -m rankoto.embed` first.")
    if not is_current(path, products):
        raise ValueError(
            f"{path} was made from a different catalogue or model. "
            "Run `python -m rankoto.embed` again."
        )
    with np.load(path) as saved:
        return saved["vectors"]


def estimate_seconds(model: SentenceTransformer, texts: list[str]) -> float:
    size = min(config.ESTIMATE_SAMPLE_SIZE, len(texts))
    rows = np.random.default_rng(config.SEED).choice(len(texts), size, replace=False)
    sample = [texts[row] for row in rows]
    encode(model, sample[: config.E5_BATCH_SIZE], PASSAGE_PREFIX)
    start = time.perf_counter()
    encode(model, sample, PASSAGE_PREFIX)
    busy = (time.perf_counter() - start) * len(texts) / size
    return busy * (1 + config.PAUSE_RATIO)


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed both catalogues with e5.")
    parser.add_argument("--estimate-only", action="store_true")
    estimate_only = parser.parse_args().estimate_only

    catalogue = pd.read_parquet(
        config.CATALOGUE_PATH, columns=["product_locale", "product_id", "text"]
    )
    model = load_model()
    print(f"device: {model.device}, token limit: {model.max_seq_length}")
    for locale in config.LOCALES:
        products = catalogue[catalogue["product_locale"] == locale]
        texts = products["text"].tolist()
        truncated = count_truncated(model.tokenizer, texts, model.max_seq_length)
        print(
            f"{locale}: {len(texts)} products, {truncated} truncated "
            f"({truncated / len(texts):.1%})"
        )
        path = embeddings_path(locale)
        if not estimate_only and is_current(path, products):
            print(f"{locale}: embeddings are up to date, skipping")
            continue
        print(f"{locale}: estimated encoding time {estimate_seconds(model, texts):.0f} s")
        if estimate_only:
            continue
        start = time.perf_counter()
        vectors = encode_catalogue(model, texts)
        save_embeddings(path, vectors, products)
        print(f"{locale}: encoded and saved in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
