from html import escape

import pandas as pd
import streamlit as st

from rankoto import config
from rankoto.service import Hit, Engine, hits, load_engine, load_serving_model, search

LANGUAGES = {"English": "us", "Japanese": "jp"}
COLUMNS = [
    ("Keyword search", "BM25", "BM25"),
    ("Semantic search", "e5", "Fine-tuned e5 and FAISS"),
    ("Hybrid and reranked", "LambdaMART", "RRF fusion, then LambdaMART"),
]
LABELS = {"E": "Exact", "S": "Substitute", "C": "Complement", "I": "Irrelevant"}
STYLE = """
<style>
.block-container {padding-top: 2.5rem; max-width: 1200px;}
.hit {display: flex; gap: 10px; padding: 9px 0; border-top: 1px solid #e5e5e5; height: 76px;}
.rank {color: #888; width: 14px; flex: none;}
.title {font-size: 14px; line-height: 1.35; overflow: hidden; display: -webkit-box;
        -webkit-line-clamp: 2; -webkit-box-orient: vertical;}
.meta {font-size: 12px; color: #777; margin-top: 3px; white-space: nowrap;}
.E {color: #17713a; font-weight: 600;}
.S {color: #8a5a00; font-weight: 600;}
.C, .I {color: #777;}
</style>
"""


@st.cache_resource(show_spinner="Loading the model")
def serving_model():
    return load_serving_model()


@st.cache_resource(show_spinner="Building the search indexes")
def engine_for(locale: str) -> Engine:
    return load_engine(serving_model(), locale)


@st.cache_data
def esci_labels(locale: str) -> dict[tuple[str, str], str]:
    rows = pd.read_parquet(
        config.JUDGEMENTS_PATH, filters=[("product_locale", "==", locale)]
    )
    return dict(zip(zip(rows["query"], rows["product_id"]), rows["esci_label"]))


def result_html(hit: Hit, label: str | None) -> str:
    meta = [escape(hit.brand[:30])] if hit.brand else []
    if label:
        meta.append(f'<span class="{label}">{LABELS[label]}</span>')
    return (
        f'<div class="hit"><div class="rank">{hit.rank}</div><div>'
        f'<div class="title">{escape(hit.title)}</div>'
        f'<div class="meta">{" · ".join(meta)}</div></div></div>'
    )


def main() -> None:
    st.set_page_config(page_title="Rankoto", layout="wide")
    st.html(STYLE)
    st.title("Rankoto")
    st.caption("Product search over 100,000 Amazon products in English and Japanese")

    left, right = st.columns([1, 3], vertical_alignment="bottom")
    language = left.radio("Catalogue", list(LANGUAGES), horizontal=True)
    query = right.text_input("Search", max_chars=config.MAX_QUERY_LENGTH).strip()

    locale = LANGUAGES[language]
    engine = engine_for(locale)
    if not query:
        return

    run = search(engine, query)
    labels = esci_labels(locale)
    for column, (heading, method, detail) in zip(st.columns(3, gap="medium"), COLUMNS):
        with column:
            st.subheader(heading)
            st.caption(f"{detail} · {run.milliseconds[method]:.0f} ms")
            found = hits(engine, run.rankings[method], config.APP_RESULTS)
            if not found:
                st.write("No products found.")
                continue
            st.html(
                STYLE
                + "".join(
                    result_html(hit, labels.get((query, hit.product_id))) for hit in found
                )
            )


if __name__ == "__main__":
    main()
