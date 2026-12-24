import numpy as np
import pandas as pd

from rankoto import config
from rankoto.embed import PASSAGE_PREFIX, QUERY_PREFIX


def split_train_queries(
    judgements: pd.DataFrame,
    share: float = config.FINETUNE_SHARE,
    seed: int = config.SEED,
) -> tuple[set[int], set[int]]:
    train = judgements[judgements["split"] == "train"]
    finetune: set[int] = set()
    ranker: set[int] = set()
    for locale in config.LOCALES:
        rng = np.random.default_rng(seed)
        ids = np.sort(train.loc[train["product_locale"] == locale, "query_id"].unique())
        chosen = set(rng.choice(ids, round(len(ids) * share), replace=False).tolist())
        finetune |= chosen
        ranker |= set(ids.tolist()) - chosen
    return finetune, ranker


def finetune_pairs(
    judgements: pd.DataFrame, catalogue: pd.DataFrame, query_ids: set[int]
) -> pd.DataFrame:
    wanted = judgements[
        judgements["query_id"].isin(query_ids)
        & (judgements["split"] == "train")
        & (judgements["esci_label"] == "E")
    ]
    joined = wanted.merge(
        catalogue[["product_locale", "product_id", "text"]],
        on=["product_locale", "product_id"],
        how="left",
        validate="many_to_one",
    )
    if joined["text"].isna().any():
        raise ValueError(
            f"{int(joined['text'].isna().sum())} pairs have no text in the catalogue. "
            "Run `python -m rankoto.prepare` again."
        )
    return pd.DataFrame(
        {
            "product_locale": joined["product_locale"],
            "query_id": joined["query_id"],
            "anchor": QUERY_PREFIX + joined["query"],
            "positive": PASSAGE_PREFIX + joined["text"],
        }
    )


def pair_counts(
    pairs: pd.DataFrame,
    judgements: pd.DataFrame,
    finetune: set[int],
    ranker: set[int],
) -> pd.DataFrame:
    rows = []
    for locale in config.LOCALES:
        ids = set(judgements.loc[judgements["product_locale"] == locale, "query_id"])
        mine = pairs[pairs["product_locale"] == locale]
        rows.append(
            {
                "locale": locale,
                "finetune_queries": len(ids & finetune),
                "ranker_queries": len(ids & ranker),
                "finetune_queries_with_a_pair": mine["query_id"].nunique(),
                "pairs": len(mine),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    judgements = pd.read_parquet(config.JUDGEMENTS_PATH)
    catalogue = pd.read_parquet(
        config.CATALOGUE_PATH, columns=["product_locale", "product_id", "text"]
    )
    finetune, ranker = split_train_queries(judgements)
    pairs = finetune_pairs(judgements, catalogue, finetune)
    counts = pair_counts(pairs, judgements, finetune, ranker)

    config.PAIRS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(config.PAIRS_PATH, index=False)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    counts.to_csv(config.PAIR_COUNTS_PATH, index=False)
    print(counts.to_string(index=False))
    print(f"\n{len(pairs)} pairs saved to {config.PAIRS_PATH}")


if __name__ == "__main__":
    main()
