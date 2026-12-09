"""Label-independent punctuation normalization for the formatting ablation."""
import re


def normalize_formatting(text):
    # Remove whitespace immediately inside brackets and before punctuation.
    # Preserve ellipses, expressive !/? sequences, casing and words.
    # Exclude !=, which is common in the scientific domain.
    text = re.sub(r"\s+([,.;:?%\)\]\}]|!(?!=))", r"\1", text)
    text = re.sub(r"([\(\[\{])\s+", r"\1", text)
    # M4 human passages contain empty comma-separated fragments. Collapse
    # adjacent commas equally for both labels, leaving ordinary commas intact.
    text = re.sub(r",(?:\s*,)+", ",", text)
    return " ".join(text.split())
