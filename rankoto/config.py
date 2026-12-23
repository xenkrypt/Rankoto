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
