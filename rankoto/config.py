from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
RESULTS_DIR = ROOT_DIR / "results"

EXAMPLES_PATH = RAW_DATA_DIR / "shopping_queries_dataset_examples.parquet"
PRODUCTS_PATH = RAW_DATA_DIR / "shopping_queries_dataset_products.parquet"
DATA_URL = (
    "https://media.githubusercontent.com/media/amazon-science/esci-data/"
    "main/shopping_queries_dataset/"
)

PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
JUDGEMENTS_PATH = PROCESSED_DATA_DIR / "judgements.parquet"
CATALOGUE_PATH = PROCESSED_DATA_DIR / "catalogue.parquet"
COUNTS_PATH = RESULTS_DIR / "data_counts.csv"

LOCALES = ("us", "jp")
SEED = 42
PRODUCTS_PER_LOCALE = 50_000
VALIDATION_SHARE = 0.10

BASELINE_RESULTS_PATH = RESULTS_DIR / "baselines_validation.csv"
COMPARISON_PATH = RESULTS_DIR / "comparison_validation.csv"

RANKER_CHECK_PATH = RESULTS_DIR / "baseline_rankers_validation.csv"
FOREST_TREES = 200
FOREST_MIN_LEAF = 20
LAMBDAMART_TRIALS_PATH = RESULTS_DIR / "lambdamart_settings.csv"
LAMBDAMART_SETTINGS = [
    {"num_leaves": 7, "min_child_samples": 50},
    {"num_leaves": 15, "min_child_samples": 50},
    {"num_leaves": 31, "min_child_samples": 20},
]
LAMBDAMART_MAX_TREES = 1000
LAMBDAMART_LEARNING_RATE = 0.05
EARLY_STOPPING_ROUNDS = 50

RERANKING_PATH = RESULTS_DIR / "reranking_validation.csv"
IMPORTANCE_PATH = RESULTS_DIR / "feature_importance.csv"
QUERY_SCORES_PATH = RESULTS_DIR / "reranking_queries.csv"

FEATURES_DIR = ROOT_DIR / "data" / "features"
EMBEDDINGS_DIR = ROOT_DIR / "data" / "embeddings"
E5_MODEL = "intfloat/multilingual-e5-small"
E5_BATCH_SIZE = 16
E5_CHUNK_SIZE = 512
ESTIMATE_SAMPLE_SIZE = 256

CPU_THREADS = 2
PAUSE_RATIO = 1.0

TOP_K = 50
RRF_K = 60
NDCG_K = 10
RECALL_K = 50
