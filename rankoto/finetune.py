import argparse
import tempfile
import time
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

from rankoto import config
from rankoto.embed import PASSAGE_PREFIX, encode, load_model


def load_pairs() -> Dataset:
    if not config.PAIRS_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {config.PAIRS_PATH}. Run `python -m rankoto.finetune_data` first."
        )
    pairs = pd.read_parquet(config.PAIRS_PATH, columns=["anchor", "positive"])
    return Dataset.from_pandas(pairs[["anchor", "positive"]], preserve_index=False)


def training_arguments(
    output_dir: Path, epochs: int, max_steps: int = -1
) -> SentenceTransformerTrainingArguments:
    return SentenceTransformerTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=config.FINETUNE_BATCH_SIZE,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        learning_rate=config.FINETUNE_LEARNING_RATE,
        warmup_ratio=config.FINETUNE_WARMUP_SHARE,
        fp16=torch.cuda.is_available(),
        seed=config.SEED,
        logging_steps=5 if max_steps > 0 else 50,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
    )


def train(
    model: SentenceTransformer,
    pairs: Dataset,
    arguments: SentenceTransformerTrainingArguments,
) -> list[dict]:
    trainer = SentenceTransformerTrainer(
        model=model,
        args=arguments,
        train_dataset=pairs,
        loss=MultipleNegativesRankingLoss(model),
    )
    trainer.train()
    return [entry for entry in trainer.state.log_history if "loss" in entry]


def check_saved_model(model: SentenceTransformer, folder: Path) -> None:
    model.save_pretrained(str(folder))
    reloaded = SentenceTransformer(str(folder), token=False)
    text = ["a kettle"]
    before = encode(model, text, PASSAGE_PREFIX)
    after = encode(reloaded, text, PASSAGE_PREFIX)
    if not (before @ after.T > 0.999).all():
        raise ValueError("The saved model does not encode like the trained one.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune e5 on Exact pairs.")
    parser.add_argument("--test-run", action="store_true")
    parser.add_argument("--epochs", type=int, default=config.FINETUNE_EPOCHS)
    chosen = parser.parse_args()

    pairs = load_pairs()
    model = load_model()
    full_steps = len(pairs) // config.FINETUNE_BATCH_SIZE * chosen.epochs
    max_steps = config.FINETUNE_TEST_STEPS if chosen.test_run else -1
    config.MODELS_DIR.mkdir(exist_ok=True)
    print(f"{len(pairs)} pairs, device: {model.device}, about {full_steps} steps in full")

    with tempfile.TemporaryDirectory(dir=config.MODELS_DIR) as scratch:
        start = time.perf_counter()
        losses = train(
            model, pairs, training_arguments(Path(scratch), chosen.epochs, max_steps)
        )
        seconds = time.perf_counter() - start
        for entry in losses:
            print(f"  step {entry['step']}: loss {entry['loss']:.4f}")

        if chosen.test_run:
            per_step = seconds / max_steps
            print(f"test run: {max_steps} steps in {seconds:.0f} s")
            print(f"estimated full training: {per_step * full_steps / 60:.0f} min")
            check_saved_model(model, Path(scratch) / "model")
            print("the model saves and reloads correctly (test copy removed)")
        else:
            model.save_pretrained(str(config.FINETUNED_DIR))
            print(f"trained in {seconds / 60:.1f} min, saved to {config.FINETUNED_DIR}")


if __name__ == "__main__":
    main()
