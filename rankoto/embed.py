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
VARIANTS = ("pretrained", "finetuned")


def finetuned_weights() -> Path:
    path = config.FINETUNED_DIR / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run `python -m rankoto.finetune`, "
            "or copy the model you trained on Colab."
        )
    return path


def load_model(variant: str = "pretrained") -> SentenceTransformer:
    if variant == "pretrained":
        return SentenceTransformer(config.E5_MODEL, token=False)
    return SentenceTransformer(str(finetuned_weights().parent), token=False)


def model_id(variant: str) -> str:
    if variant == "pretrained":
        return config.E5_MODEL
    with finetuned_weights().open("rb") as weights:
        return hashlib.file_digest(weights, "sha256").hexdigest()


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


def encode_catalogue(
    model: SentenceTransformer,
    texts: list[str],
    pause_ratio: float = config.PAUSE_RATIO,
) -> np.ndarray:
    parts = []
    for start in range(0, len(texts), config.E5_CHUNK_SIZE):
        began = time.perf_counter()
        chunk = texts[start : start + config.E5_CHUNK_SIZE]
        parts.append(encode(model, chunk, PASSAGE_PREFIX))
        time.sleep((time.perf_counter() - began) * pause_ratio)
        if len(parts) % 10 == 0:
            print(f"  {start + len(chunk)}/{len(texts)}", flush=True)
    return np.vstack(parts)


def count_truncated(tokenizer, texts: list[str], max_length: int) -> int:
    encoded = tokenizer([PASSAGE_PREFIX + text for text in texts], verbose=False)
    return sum(len(tokens) > max_length for tokens in encoded["input_ids"])


def embeddings_path(locale: str, variant: str = "pretrained") -> Path:
    folders = {
        "pretrained": config.EMBEDDINGS_DIR,
        "finetuned": config.FINETUNED_EMBEDDINGS_DIR,
    }
    return folders[variant] / f"catalogue_{locale}.npz"


def index_path(locale: str, variant: str = "pretrained") -> Path:
    return config.INDEX_DIR / variant / f"{locale}.faiss"


def fingerprint(products: pd.DataFrame, model_name: str = config.E5_MODEL) -> str:
    digest = hashlib.sha256(f"{model_name}\0{PASSAGE_PREFIX}".encode())
    for product_id, text in zip(products["product_id"], products["text"]):
        digest.update(f"\0{product_id}\0{text}".encode("utf-8"))
    return digest.hexdigest()


def save_embeddings(
    path: Path,
    vectors: np.ndarray,
    products: pd.DataFrame,
    model_name: str = config.E5_MODEL,
) -> None:
    if len(vectors) != len(products):
        raise ValueError(f"{len(vectors)} vectors for {len(products)} products.")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        vectors=vectors,
        product_ids=products["product_id"].to_numpy(dtype=str),
        fingerprint=fingerprint(products, model_name),
    )


def is_current(
    path: Path, products: pd.DataFrame, model_name: str = config.E5_MODEL
) -> bool:
    if not path.is_file():
        return False
    with np.load(path) as saved:
        return str(saved["fingerprint"]) == fingerprint(products, model_name)


def load_embeddings(
    path: Path, products: pd.DataFrame, model_name: str = config.E5_MODEL
) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run `python -m rankoto.embed` first.")
    if not is_current(path, products, model_name):
        raise ValueError(
            f"{path} was made from a different catalogue or model. "
            "Run `python -m rankoto.embed` again."
        )
    with np.load(path) as saved:
        return saved["vectors"]


def estimate_seconds(
    model: SentenceTransformer, texts: list[str], pause_ratio: float
) -> float:
    size = min(config.ESTIMATE_SAMPLE_SIZE, len(texts))
    rows = np.random.default_rng(config.SEED).choice(len(texts), size, replace=False)
    sample = [texts[row] for row in rows]
    encode(model, sample[: config.E5_BATCH_SIZE], PASSAGE_PREFIX)
    start = time.perf_counter()
    encode(model, sample, PASSAGE_PREFIX)
    busy = (time.perf_counter() - start) * len(texts) / size
    return busy * (1 + pause_ratio)


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed both catalogues with e5.")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--finetuned", action="store_true")
    parser.add_argument("--no-pause", action="store_true")
    arguments = parser.parse_args()
    estimate_only = arguments.estimate_only
    variant = "finetuned" if arguments.finetuned else "pretrained"
    pause_ratio = 0.0 if arguments.no_pause else config.PAUSE_RATIO

    catalogue = pd.read_parquet(
        config.CATALOGUE_PATH, columns=["product_locale", "product_id", "text"]
    )
    model = load_model(variant)
    name = model_id(variant)
    print(f"device: {model.device}, token limit: {model.max_seq_length}")
    for locale in config.LOCALES:
        products = catalogue[catalogue["product_locale"] == locale]
        texts = products["text"].tolist()
        truncated = count_truncated(model.tokenizer, texts, model.max_seq_length)
        print(
            f"{locale}: {len(texts)} products, {truncated} truncated "
            f"({truncated / len(texts):.1%})"
        )
        path = embeddings_path(locale, variant)
        if not estimate_only and is_current(path, products, name):
            print(f"{locale}: embeddings are up to date, skipping")
            continue
        print(f"{locale}: estimated encoding time {estimate_seconds(model, texts, pause_ratio):.0f} s")
        if estimate_only:
            continue
        start = time.perf_counter()
        vectors = encode_catalogue(model, texts, pause_ratio)
        save_embeddings(path, vectors, products, name)
        print(f"{locale}: encoded and saved in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
