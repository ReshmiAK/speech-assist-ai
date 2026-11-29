"""Fuzzy emergency keyword matching (stammered words come out distorted)."""
import difflib

from .stammer import norm


def find_keywords(text: str, keywords, cutoff: float = 0.8) -> list[str]:
    hits = []
    kws = [k.lower() for k in keywords]
    for token in text.split():
        # "h-h-help" -> "help": also try the last hyphen-separated piece
        n = norm(token)
        candidates = {n, n.split("-")[-1]} - {""}
        for c in candidates:
            m = difflib.get_close_matches(c, kws, n=1, cutoff=cutoff)
            if m and m[0] not in hits:
                hits.append(m[0])
    return hits
