import os

from rankoto import config

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ.setdefault(variable, str(config.CPU_THREADS))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
