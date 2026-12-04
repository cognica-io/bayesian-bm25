#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Text-based document identity, deduplication, and near-duplicate checks.

Implements Section 6.1 and Remark 4.12 of "From Scores to Evidence", and
adds a token-shingle near-duplicate diagnostic addressing Section 6.10 #8:

* :func:`deduplicate_corpus` merges documents sharing an exact
  ``(title, body)`` pair into canonical representatives while preserving
  alias mappings;
* :func:`merge_alias_judgments` merges relevance judgments across query and
  document aliases at their maximum grade;
* :func:`exclude_query_copies` identifies document indices matching a
  query's ID or exact body text so query copies are excluded before
  retrieval, density estimation, and count solving;
* :func:`find_near_duplicates` detects near-duplicate document pairs via
  word-shingle Jaccard similarity.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"\w+")


@dataclass(frozen=True)
class CanonicalCorpus:
    """Deduplicated corpus with explicit alias mappings."""

    canonical_ids: list[str]
    titles: list[str]
    bodies: list[str]
    alias_to_canonical: dict[str, str]
    canonical_to_aliases: dict[str, list[str]]
    kept_positions: list[int]


def deduplicate_corpus(
    doc_ids: Sequence[str],
    bodies: Sequence[str],
    titles: Sequence[str] | None = None,
) -> CanonicalCorpus:
    """Merge documents with identical ``(title, body)`` text (Section 6.1).

    Matching on ``(title, body)`` rather than body alone prevents merging
    distinct papers that share a boilerplate abstract notice (such as on
    SciDocs) while unifying duplicate records filed under multiple IDs.
    """
    n = len(doc_ids)
    if len(bodies) != n:
        raise ValueError("doc_ids and bodies must have the same length")
    resolved_titles = [""] * n if titles is None else list(titles)
    if len(resolved_titles) != n:
        raise ValueError("titles must match doc_ids length")

    seen: dict[tuple[str, str], str] = {}
    alias_to_canonical: dict[str, str] = {}
    canonical_to_aliases: dict[str, list[str]] = {}
    canonical_ids: list[str] = []
    out_titles: list[str] = []
    out_bodies: list[str] = []
    kept_positions: list[int] = []

    for pos, (doc_id, title, body) in enumerate(
        zip(doc_ids, resolved_titles, bodies, strict=True)
    ):
        key = (title, body)
        if key not in seen:
            seen[key] = doc_id
            canonical_ids.append(doc_id)
            out_titles.append(title)
            out_bodies.append(body)
            kept_positions.append(pos)
            canonical_to_aliases[doc_id] = []
        canonical = seen[key]
        alias_to_canonical[doc_id] = canonical
        canonical_to_aliases[canonical].append(doc_id)

    return CanonicalCorpus(
        canonical_ids=canonical_ids,
        titles=out_titles,
        bodies=out_bodies,
        alias_to_canonical=alias_to_canonical,
        canonical_to_aliases=canonical_to_aliases,
        kept_positions=kept_positions,
    )


def merge_alias_judgments(
    qrels: Mapping[str, Mapping[str, int]],
    query_alias_to_canonical: Mapping[str, str],
    doc_alias_to_canonical: Mapping[str, str],
) -> dict[str, dict[str, int]]:
    """Merge relevance judgments across aliased queries and documents at max grade."""
    merged: dict[str, dict[str, int]] = {}
    for qid, judgments in qrels.items():
        canon_q = query_alias_to_canonical.get(qid, qid)
        bucket = merged.setdefault(canon_q, {})
        for doc_id, grade in judgments.items():
            canon_d = doc_alias_to_canonical.get(doc_id, doc_id)
            bucket[canon_d] = max(bucket.get(canon_d, grade), int(grade))
    return merged


def exclude_query_copies(
    query_id: str,
    query_text: str,
    corpus_ids: Sequence[str],
    corpus_bodies: Sequence[str],
    *,
    query_aliases: Sequence[str] | None = None,
) -> list[int]:
    """Return corpus positions whose ID or exact body text matches the query.

    Excluding query copies before retrieval and calibration prevents exact
    duplicates from distorting ranking metrics (Section 6.3) or collapsing
    gap-detection KDE weights onto a zero-distance spike (Remark 4.12).
    """
    if len(corpus_ids) != len(corpus_bodies):
        raise ValueError("corpus_ids and corpus_bodies must have the same length")
    aliases = {query_id}
    if query_aliases is not None:
        aliases.update(query_aliases)
    return [
        pos
        for pos, (did, body) in enumerate(zip(corpus_ids, corpus_bodies, strict=True))
        if did in aliases or body == query_text
    ]


def _word_shingles(text: str, shingle_size: int) -> frozenset[tuple[str, ...]]:
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return frozenset()
    if len(tokens) < shingle_size:
        return frozenset([tuple(tokens)])
    return frozenset(
        tuple(tokens[i : i + shingle_size])
        for i in range(len(tokens) - shingle_size + 1)
    )


def find_near_duplicates(
    texts: Sequence[str],
    *,
    threshold: float = 0.85,
    shingle_size: int = 3,
    exclude_exact: bool = False,
) -> list[tuple[int, int, float]]:
    """Detect near-duplicate text pairs by word-shingle Jaccard similarity.

    Addresses Section 6.10 #8 by identifying document pairs that differ by
    minor formatting or a few characters and thus remain distinct under
    exact-text identity. Uses an inverted shingle posting index so only
    pairs sharing at least one shingle are compared.

    Parameters
    ----------
    texts : sequence of str
        Document or query texts to inspect.
    threshold : float
        Minimum Jaccard similarity in ``(0, 1]`` to report a pair.
    shingle_size : int
        Number of consecutive word tokens per shingle (>= 1).
    exclude_exact : bool
        If True, omit pairs whose raw texts are character-for-character
        identical.

    Returns
    -------
    list of ``(idx_a, idx_b, jaccard)`` sorted by descending similarity.
    """
    if not (0.0 < threshold <= 1.0):
        raise ValueError("threshold must lie in (0, 1]")
    if shingle_size < 1:
        raise ValueError("shingle_size must be >= 1")

    shingles = [_word_shingles(text, shingle_size) for text in texts]
    postings: dict[tuple[str, ...], list[int]] = {}
    for idx, sset in enumerate(shingles):
        for sh in sset:
            postings.setdefault(sh, []).append(idx)

    intersections: dict[tuple[int, int], int] = {}
    for doc_list in postings.values():
        if len(doc_list) < 2:
            continue
        for i_pos in range(len(doc_list)):
            a = doc_list[i_pos]
            for j_pos in range(i_pos + 1, len(doc_list)):
                b = doc_list[j_pos]
                pair = (a, b)
                intersections[pair] = intersections.get(pair, 0) + 1

    results: list[tuple[int, int, float]] = []
    for (a, b), inter in intersections.items():
        if exclude_exact and texts[a] == texts[b]:
            continue
        union = len(shingles[a]) + len(shingles[b]) - inter
        if union <= 0:
            continue
        jaccard = inter / float(union)
        if jaccard >= threshold:
            results.append((a, b, jaccard))

    results.sort(key=lambda item: (-item[2], item[0], item[1]))
    return results
