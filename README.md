<div align="center">

# Rankoto

**Product search and ranking for English and Japanese shopping queries**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Sentence_Transformers-e5--small-FFB000)
![FAISS](https://img.shields.io/badge/FAISS-vector_search-0467DF)
![LightGBM](https://img.shields.io/badge/LightGBM-LambdaMART-2E8B57)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)

<img src="docs/demo.gif" alt="Searching the English and Japanese catalogues side by side" width="900">

</div>

## Overview

Rankoto searches about 100,000 Amazon products from the
[ESCI shopping queries dataset](https://github.com/amazon-science/esci-data),
split evenly between English and Japanese. Keyword and semantic search each find
candidates, the two lists are fused, and a learned ranker orders the result.

- **Hybrid retrieval:** BM25 and `multilingual-e5-small` with FAISS, combined by reciprocal rank fusion
- **Learning to rank:** Logistic Regression, Random Forest and LightGBM LambdaMART
- **Fine-tuning:** e5 trained on query and product pairs, raising Japanese Recall@50 from 0.533 to 0.630
- **Better ranking than BM25:** NDCG@10 up 12% in English and 10% in Japanese on the test queries
- **Serving:** FastAPI endpoint and Streamlit app, with p95 ranking latency under 150 ms on a laptop CPU

## How it works

### Search

```mermaid
flowchart LR
    Q([Query]) --> B["BM25<br/>top 50"]
    Q --> E["e5 + FAISS<br/>top 50"]
    B --> F["Rank fusion"]
    E --> F
    F --> R["LambdaMART"]
    R --> T([Ranked products])
```

The ranker uses six features: BM25 score, embedding similarity, brand match,
word overlap, title length and fusion score.

### Training

```mermaid
flowchart LR
    D([Training queries]) --> A["Half: Exact pairs"]
    D --> C["Half: labelled pairs"]
    A --> M["Fine-tune e5"]
    M --> I["FAISS indexes"]
    I --> L["Train rankers"]
    C --> L
```

## Results

Test split: 729 English and 549 Japanese queries. Higher is better.

| Method                       | English NDCG@10 | English Recall@50 | Japanese NDCG@10 | Japanese Recall@50 |
|:-----------------------------|:---------------:|:-----------------:|:----------------:|:------------------:|
| BM25                         |      0.513      |       0.595       |      0.598       |       0.589        |
| e5, pretrained               |      0.556      |       0.636       |      0.552       |       0.533        |
| e5, fine-tuned               |      0.558      |       0.670       |      0.622       |       0.630        |
| Hybrid, pretrained           |    **0.577**    |       0.667       |      0.627       |       0.625        |
| Hybrid, fine-tuned           |      0.575      |     **0.691**     |      0.646       |     **0.661**      |
| Hybrid + LambdaMART, fine-tuned |   0.547      |     **0.691**     |    **0.655**     |     **0.661**      |

| Performance (about 50,000 products per language) | English | Japanese |
|:-------------------------------------------------|:-------:|:--------:|
| p95 latency, BM25                                | 100 ms  |  105 ms  |
| p95 latency, e5                                  |  44 ms  |   50 ms  |
| p95 latency, full pipeline                       | 141 ms  |  147 ms  |
| FAISS index size                                 |  77 MB  |   77 MB  |
| BM25 index size                                  |  30 MB  |   19 MB  |

Latency was measured one query at a time on a laptop CPU with 2 threads.

## Getting started

### 1. Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate with `source .venv/bin/activate`.

### 2. Download the data

Save these two files from
[ESCI](https://github.com/amazon-science/esci-data/tree/main/shopping_queries_dataset)
into `data/raw/`:

- `shopping_queries_dataset_examples.parquet`
- `shopping_queries_dataset_products.parquet`

### 3. Build the models and indexes

Run these in order. A GPU is recommended for the embedding and fine-tuning steps.

```bash
python -m rankoto.prepare
python -m rankoto.embed
python -m rankoto.finetune_data
python -m rankoto.finetune
python -m rankoto.embed --finetuned
python -m rankoto.compare_finetuned
python -m rankoto.compare_rankers
```

### 4. Search

```bash
python -m streamlit run app.py
```

```bash
python -m uvicorn rankoto.api:app
```

Then open `http://127.0.0.1:8000/search?q=wireless+earbuds&locale=us`, or
`http://127.0.0.1:8000/docs` for the interactive documentation.

| Parameter | Values                               | Default      |
|:----------|:-------------------------------------|:-------------|
| `q`       | 1 to 200 characters                  | required     |
| `locale`  | `us`, `jp`                           | `us`         |
| `method`  | `bm25`, `e5`, `fusion`, `lambdamart` | `lambdamart` |
| `top_k`   | 1 to 50                              | `10`         |

### 5. Evaluate

```bash
python -m rankoto.compare_final --split test
python -m rankoto.measure
```

## Project structure

```text
app.py                  Streamlit app
rankoto/
├── api.py              FastAPI endpoint
├── service.py          Loading and search for the app and API
├── pipeline.py         One query through every method
├── data.py, prepare.py Loading, sampling and splitting
├── text.py             Cleaning and tokenizing
├── search.py           TF-IDF and BM25
├── embed.py            e5 embeddings
├── semantic.py         FAISS search
├── fusion.py           Reciprocal rank fusion
├── features.py         Ranking features
├── rankers.py          Ranking models
├── finetune*.py        e5 fine-tuning
├── compare*.py         Evaluation on validation and test queries
├── measure.py          Latency and index size
├── failures.py         Queries that score zero
└── metrics.py          NDCG@10 and Recall@50
```

## Data

[Amazon ESCI](https://github.com/amazon-science/esci-data), released by Amazon
Science under the Apache 2.0 licence.
