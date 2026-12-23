import html
import re
import unicodedata
from functools import lru_cache

import pandas as pd
from fugashi import Tagger

WORD = re.compile(r"\w+")
HTML_TAG = re.compile(r"</?[a-zA-Z][^<>]*>")
TEXT_FIELDS = ["product_title", "product_brand", "product_description"]


def clean_text(value: str | None) -> str:
    if not isinstance(value, str):
        return ""
    without_tags = HTML_TAG.sub(" ", html.unescape(value))
    return " ".join(without_tags.split())


@lru_cache(maxsize=1)
def japanese_tagger() -> Tagger:
    return Tagger()


def tokenize(text: str, locale: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    if locale == "us":
        return WORD.findall(text)
    if locale == "jp":
        words = [word.surface for word in japanese_tagger()(text)]
        return [word for word in words if WORD.search(word)]
    raise ValueError(f"Unknown locale {locale!r}: expected 'us' or 'jp'.")


def build_product_text(products: pd.DataFrame) -> pd.Series:
    cleaned = [products[field].map(clean_text) for field in TEXT_FIELDS]
    texts = [" ".join(filter(None, parts)) for parts in zip(*cleaned)]
    return pd.Series(texts, index=products.index, dtype="str")
