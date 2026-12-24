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

RANKING_RESULTS_DIR = RESULTS_DIR / "fusion_feature"
RANKER_CHECK_PATH = RANKING_RESULTS_DIR / "baseline_rankers_validation.csv"
FOREST_TREES = 200
FOREST_MIN_LEAF = 20
LAMBDAMART_TRIALS_PATH = RANKING_RESULTS_DIR / "lambdamart_settings.csv"
LAMBDAMART_SETTINGS = [
    {"num_leaves": 7, "min_child_samples": 50},
    {"num_leaves": 15, "min_child_samples": 50},
    {"num_leaves": 31, "min_child_samples": 20},
]
LAMBDAMART_MAX_TREES = 1000
LAMBDAMART_LEARNING_RATE = 0.05
EARLY_STOPPING_ROUNDS = 50

RERANKING_PATH = RANKING_RESULTS_DIR / "reranking_validation.csv"
IMPORTANCE_PATH = RANKING_RESULTS_DIR / "feature_importance.csv"
QUERY_SCORES_PATH = RANKING_RESULTS_DIR / "reranking_queries.csv"

FEATURES_DIR = ROOT_DIR / "data" / "features"
EMBEDDINGS_DIR = ROOT_DIR / "data" / "embeddings"
E5_MODEL = "intfloat/multilingual-e5-small"
E5_BATCH_SIZE = 16
E5_CHUNK_SIZE = 512
ESTIMATE_SAMPLE_SIZE = 256

FINETUNE_SHARE = 0.5
PAIRS_PATH = ROOT_DIR / "data" / "finetune" / "pairs.parquet"
PAIR_COUNTS_PATH = RESULTS_DIR / "finetune_pair_counts.csv"

MODELS_DIR = ROOT_DIR / "models"
FINETUNED_DIR = MODELS_DIR / "e5-finetuned"
FINETUNE_EPOCHS = 1
FINETUNE_BATCH_SIZE = 32
FINETUNE_LEARNING_RATE = 2e-5
FINETUNE_WARMUP_SHARE = 0.1
FINETUNE_TEST_STEPS = 20
FINETUNED_EMBEDDINGS_DIR = EMBEDDINGS_DIR / "finetuned"
INDEX_DIR = ROOT_DIR / "data" / "indexes"
FINETUNED_RESULTS_DIR = RESULTS_DIR / "finetune"
RETRIEVAL_COMPARISON_PATH = FINETUNED_RESULTS_DIR / "retrieval_validation.csv"
RANKERS_COMPARISON_PATH = FINETUNED_RESULTS_DIR / "rankers_validation.csv"
RANKERS_QUERIES_PATH = FINETUNED_RESULTS_DIR / "rankers_queries.csv"
RANKERS_IMPORTANCE_PATH = FINETUNED_RESULTS_DIR / "rankers_feature_importance.csv"
RANKERS_SETTINGS_PATH = FINETUNED_RESULTS_DIR / "rankers_lambdamart_settings.csv"
RANKER_MODELS_DIR = MODELS_DIR / "rankers"

FINAL_RESULTS_DIR = RESULTS_DIR / "final"
TEST_COMPARISON_PATH = FINAL_RESULTS_DIR / "test_comparison.csv"
TEST_QUERIES_PATH = FINAL_RESULTS_DIR / "test_queries.csv"

CPU_THREADS = 2
PAUSE_RATIO = 1.0

TOP_K = 50
RRF_K = 60
NDCG_K = 10
RECALL_K = 50

SERVED_VARIANT = "finetuned"
SERVED_METHOD = "LambdaMART"
LATENCY_PERCENTILE = 95
WARMUP_QUERIES = 5
LATENCY_PATH = FINAL_RESULTS_DIR / "latency.csv"
INDEX_SIZE_PATH = FINAL_RESULTS_DIR / "index_size.csv"
FAILURES_PER_LOCALE = 10
MAX_QUERY_LENGTH = 200
DEFAULT_RESULTS = 10
APP_RESULTS = 5
FAILURE_CASES_PATH = FINAL_RESULTS_DIR / "failure_cases.md"
