#
# Bayesian BM25
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Lightweight pure-NumPy HNSW graph index for Section 4.7 ablations.

Exposes the graph statistics analyzed in Section 4.7 of "From Scores to
Evidence": incident edge distances, per-node k-th neighbor distances,
corpus median sparsity statistics, and per-query search trajectories.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

_EPSILON = 1e-12


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, _EPSILON)


@dataclass(frozen=True)
class HNSWSearchResult:
    """Result and search-trajectory diagnostics of an HNSW query."""

    indices: np.ndarray
    scores: np.ndarray
    distances: np.ndarray
    visited_indices: np.ndarray
    visited_distances: np.ndarray
    kth_distances: np.ndarray
    local_edge_distances: np.ndarray


class SimpleHNSW:
    """A compact hierarchical navigable small-world cosine index in NumPy."""

    def __init__(
        self,
        embeddings: np.ndarray,
        layers: list[list[list[int]]],
        entry_point: int,
        *,
        m: int,
        ef_search: int,
        edge_distances: np.ndarray,
        node_local_edge_distances: np.ndarray,
        node_kth_distances: np.ndarray,
    ) -> None:
        self.embeddings = embeddings
        self.layers = layers
        self.entry_point = int(entry_point)
        self.m = int(m)
        self.ef_search = int(ef_search)
        self.n_docs = int(embeddings.shape[0])
        self.dim = int(embeddings.shape[1])
        self.edge_distances = np.asarray(edge_distances, dtype=np.float64)
        self.node_local_edge_distances = np.asarray(node_local_edge_distances, dtype=np.float64)
        self.node_kth_distances = np.asarray(node_kth_distances, dtype=np.float64)
        self.global_median_edge = (
            float(np.median(self.edge_distances)) if self.edge_distances.size else 1.0
        )
        self.global_median_kth = (
            float(np.median(self.node_kth_distances)) if self.node_kth_distances.size else 1.0
        )

    @classmethod
    def build(
        cls,
        embeddings: np.ndarray,
        *,
        m: int = 12,
        ef_construction: int = 32,
        ef_search: int = 64,
        kth: int = 5,
        seed: int = 42,
    ) -> SimpleHNSW:
        """Build a hierarchical navigable small-world graph over L2-normalized vectors."""
        emb = _l2_normalize_rows(np.asarray(embeddings, dtype=np.float32))
        n_docs = int(emb.shape[0])
        if n_docs == 0:
            raise ValueError("embeddings must not be empty")
        if m < 2:
            raise ValueError("m must be >= 2")

        rng = np.random.default_rng(seed)
        ml = 1.0 / math.log(float(m))
        levels = np.floor(-np.log(np.maximum(rng.random(n_docs), 1e-12)) * ml).astype(int)
        max_level = int(np.max(levels))
        layers: list[list[list[int]]] = [[[] for _ in range(n_docs)] for _ in range(max_level + 1)]
        entry = 0
        entry_level = int(levels[0])

        def dist(a: int, vec: np.ndarray) -> float:
            return float(max(0.0, 1.0 - float(np.dot(emb[a], vec))))

        def greedy_layer(vec: np.ndarray, ep: int, level: int) -> int:
            curr = ep
            curr_d = dist(curr, vec)
            improved = True
            while improved:
                improved = False
                for nb in layers[level][curr]:
                    d = dist(nb, vec)
                    if d < curr_d:
                        curr, curr_d = nb, d
                        improved = True
            return curr

        def search_layer(vec: np.ndarray, ep: int, ef: int, level: int) -> list[tuple[float, int]]:
            d0 = dist(ep, vec)
            visited = {ep}
            candidates = [(d0, ep)]
            best = [(-d0, ep)]
            while candidates:
                c_dist, c_id = heapq.heappop(candidates)
                worst_d = -best[0][0]
                if c_dist > worst_d and len(best) >= ef:
                    break
                for nb in layers[level][c_id]:
                    if nb in visited:
                        continue
                    visited.add(nb)
                    d = dist(nb, vec)
                    if len(best) < ef or d < -best[0][0]:
                        heapq.heappush(candidates, (d, nb))
                        heapq.heappush(best, (-d, nb))
                        if len(best) > ef:
                            heapq.heappop(best)
            return sorted((-neg_d, nid) for neg_d, nid in best)

        for node in range(1, n_docs):
            vec = emb[node]
            lvl = int(levels[node])
            curr = entry
            for lc in range(entry_level, lvl, -1):
                curr = greedy_layer(vec, curr, lc)
            for lc in range(min(lvl, entry_level), -1, -1):
                neighbors = search_layer(vec, curr, ef_construction, lc)
                curr = neighbors[0][1]
                max_conn = m * 2 if lc == 0 else m
                selected = [nid for _, nid in neighbors[:max_conn] if nid != node]
                layers[lc][node] = selected
                for nb in selected:
                    adj = layers[lc][nb]
                    if node not in adj:
                        adj.append(node)
                        if len(adj) > max_conn:
                            nb_vec = emb[nb]
                            adj.sort(key=lambda other: dist(other, nb_vec))
                            del adj[max_conn:]
            if lvl > entry_level:
                entry = node
                entry_level = lvl

        # Extract layer-0 graph edge distances and per-node k-th neighbor distance.
        edge_list: list[float] = []
        node_local_edge = np.zeros(n_docs, dtype=np.float64)
        node_kth = np.zeros(n_docs, dtype=np.float64)
        base_layer = layers[0]
        for node in range(n_docs):
            adj = base_layer[node]
            if not adj:
                node_local_edge[node] = 1.0
                node_kth[node] = 1.0
                continue
            nb_dists = np.maximum(0.0, 1.0 - (emb[adj] @ emb[node]).astype(np.float64))
            edge_list.extend(nb_dists.tolist())
            node_local_edge[node] = float(np.mean(nb_dists))
            sorted_d = np.sort(nb_dists)
            k_pos = min(max(kth - 1, 0), sorted_d.size - 1)
            node_kth[node] = float(sorted_d[k_pos])

        return cls(
            embeddings=emb,
            layers=layers,
            entry_point=entry,
            m=m,
            ef_search=ef_search,
            edge_distances=np.asarray(edge_list, dtype=np.float64),
            node_local_edge_distances=node_local_edge,
            node_kth_distances=node_kth,
        )

    def search(
        self,
        query: np.ndarray,
        k: int,
        *,
        ef_search: int | None = None,
    ) -> HNSWSearchResult:
        """Search top-k approximate nearest neighbors and record full trajectory."""
        q = np.asarray(query, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), _EPSILON)
        ef = max(int(k), self.ef_search if ef_search is None else int(ef_search))

        def dist(nid: int) -> float:
            return float(max(0.0, 1.0 - float(np.dot(self.embeddings[nid], q))))

        curr = self.entry_point
        curr_d = dist(curr)
        visited_order: list[int] = [curr]
        visited_dists: list[float] = [curr_d]
        seen = {curr}
        for lc in range(len(self.layers) - 1, 0, -1):
            improved = True
            while improved:
                improved = False
                for nb in self.layers[lc][curr]:
                    d = dist(nb)
                    if nb not in seen:
                        seen.add(nb)
                        visited_order.append(nb)
                        visited_dists.append(d)
                    if d < curr_d:
                        curr, curr_d = nb, d
                        improved = True

        candidates = [(curr_d, curr)]
        best = [(-curr_d, curr)]

        base = self.layers[0]
        while candidates:
            c_dist, c_id = heapq.heappop(candidates)
            if c_dist > -best[0][0] and len(best) >= ef:
                break
            for nb in base[c_id]:
                if nb in seen:
                    continue
                seen.add(nb)
                d = dist(nb)
                visited_order.append(nb)
                visited_dists.append(d)
                if len(best) < ef or d < -best[0][0]:
                    heapq.heappush(candidates, (d, nb))
                    heapq.heappush(best, (-d, nb))
                    if len(best) > ef:
                        heapq.heappop(best)

        ranked = sorted((-neg_d, nid) for neg_d, nid in best)[: min(int(k), len(best))]
        top_ids = np.array([nid for _, nid in ranked], dtype=np.int32)
        top_dists = np.array([d for d, _ in ranked], dtype=np.float64)
        top_scores = 1.0 - top_dists

        return HNSWSearchResult(
            indices=top_ids,
            scores=top_scores,
            distances=top_dists,
            visited_indices=np.asarray(visited_order, dtype=np.int32),
            visited_distances=np.asarray(visited_dists, dtype=np.float64),
            kth_distances=self.node_kth_distances[top_ids],
            local_edge_distances=self.node_local_edge_distances[top_ids],
        )
