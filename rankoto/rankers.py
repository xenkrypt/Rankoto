import pickle
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker, early_stopping
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rankoto import config
from rankoto.features import FEATURE_NAMES, features_path
from rankoto.metrics import LABEL_GAINS

SINGLE_FEATURES = ["bm25", "e5_similarity"]


def build_rankers() -> dict[str, BaseEstimator]:
    return {
        "LogisticRegression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=config.FOREST_TREES,
            min_samples_leaf=config.FOREST_MIN_LEAF,
            n_jobs=config.CPU_THREADS,
            random_state=config.SEED,
        ),
    }


def is_exact(table: pd.DataFrame) -> np.ndarray:
    return (table["esci_label"] == "E").to_numpy()


def train_ranker(model: BaseEstimator, table: pd.DataFrame) -> BaseEstimator:
    return model.fit(table[FEATURE_NAMES].to_numpy(), is_exact(table))


def exact_probability(model: BaseEstimator, features: np.ndarray) -> np.ndarray:
    return model.predict_proba(features)[:, 1]


def rank_by_scores(scores: np.ndarray, product_ids: list[str]) -> list[str]:
    order = np.argsort(-scores, kind="stable")
    return [product_ids[position] for position in order]


def query_groups(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[int]]:
    ordered = table.sort_values("query_id", kind="stable")
    sizes = ordered.groupby("query_id", sort=False).size().tolist()
    labels = ordered["esci_label"].map(LABEL_GAINS).to_numpy()
    return ordered[FEATURE_NAMES].to_numpy(), labels, sizes


def fit_lambdamart(
    train: pd.DataFrame, validation: pd.DataFrame, setting: dict[str, int]
) -> LGBMRanker:
    features, labels, sizes = query_groups(train)
    check_features, check_labels, check_sizes = query_groups(validation)
    model = LGBMRanker(
        label_gain=sorted(LABEL_GAINS.values()),
        n_estimators=config.LAMBDAMART_MAX_TREES,
        learning_rate=config.LAMBDAMART_LEARNING_RATE,
        n_jobs=config.CPU_THREADS,
        random_state=config.SEED,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        **setting,
    )
    return model.fit(
        features,
        labels,
        group=sizes,
        eval_X=check_features,
        eval_y=check_labels,
        eval_group=[check_sizes],
        eval_names=["validation"],
        eval_at=[config.NDCG_K],
        callbacks=[early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False)],
    )


def validation_score(model: LGBMRanker) -> float:
    return model.best_score_["validation"][f"ndcg@{config.NDCG_K}"]


def train_lambdamart(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    selection_score: Callable[[LGBMRanker], float],
) -> tuple[LGBMRanker, pd.DataFrame]:
    models = [
        fit_lambdamart(train, validation, setting)
        for setting in config.LAMBDAMART_SETTINGS
    ]
    scores = [selection_score(model) for model in models]
    trials = pd.DataFrame(
        [
            {
                **setting,
                "trees": model.best_iteration_,
                f"labelled_ndcg@{config.NDCG_K}": validation_score(model),
                f"reranked_ndcg@{config.NDCG_K}": score,
            }
            for setting, model, score in zip(config.LAMBDAMART_SETTINGS, models, scores)
        ]
    )
    return models[int(np.argmax(scores))], trials


def save_rankers(rankers: dict[str, BaseEstimator], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(rankers))


def load_rankers(path: Path) -> dict[str, BaseEstimator]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run `python -m rankoto.compare_rankers` first.")
    return pickle.loads(path.read_bytes())


def load_feature_table(locale: str) -> pd.DataFrame:
    path = features_path(locale)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run `python -m rankoto.features` first.")
    return pd.read_parquet(path)


def load_train_and_validation(locale: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    table = load_feature_table(locale)
    return table[table["split"] == "train"], table[table["split"] == "validation"]


def check_locale(locale: str) -> list[dict]:
    train, validation = load_train_and_validation(locale)

    scores = {name: validation[name].to_numpy() for name in SINGLE_FEATURES}
    for name, model in build_rankers().items():
        train_ranker(model, train)
        scores[name] = exact_probability(model, validation[FEATURE_NAMES].to_numpy())

    target = is_exact(validation)
    return [
        {
            "locale": locale,
            "method": name,
            "pairs": len(validation),
            "share_exact": target.mean(),
            "roc_auc": roc_auc_score(target, score),
        }
        for name, score in scores.items()
    ]


def main() -> None:
    results = pd.DataFrame(
        [row for locale in config.LOCALES for row in check_locale(locale)]
    )
    config.RANKING_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(config.RANKER_CHECK_PATH, index=False, float_format="%.4f")
    print(results.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
