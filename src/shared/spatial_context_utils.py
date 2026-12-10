"""Shared spatial graph, anchor-sampling, split-half, PCA, and sampling helpers for Task 1.

Pure NumPy + SciPy implementation faithfully ported from SCOPE
(`scripts/benchmarks/context_generalization/`) so every OpenProblems Viash component
can run either inside an isolated Docker container or standalone via `uv run`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import hmac
import json
import os
import sys
import zlib

os.environ.setdefault("ANNDATA_AUTO_SHARD_ZARR_V3", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.spatial import Delaunay, cKDTree  # noqa: E402

# Constants matching SCOPE Round 4 protocol
LEAKAGE_BUFFER_UM = 200.0
UNANNOTATED_CONTEXT = "unannotated"
AMBIGUOUS_CONTEXT = "ambiguous"
MIN_NEIGHBORS = 3
N_DRAWS = 3
ANCHOR_BASE_SEED = 20261125

GAUSSIAN_BANDWIDTH_UM = 100.0
GAUSSIAN_CUTOFF = 0.1
DELAUNAY_MAX_UM = 200.0
KNN_CAP_QUANTILE = 0.99

TILE_UM = 400.0
N_REPEATS = 5
SPLIT_TOLERANCE = 0.10
MIN_TILES_PER_HALF = 4
MIN_CELLS_PER_HALF = 50
MAX_SPLIT_ATTEMPTS = 200
SPLIT_BASE_SEED = 20261127
HALF_A, HALF_B, UNSPLIT = 0, 1, -1

SAMPLE_BASE_SEED = 20261128
N_PCA_COMPONENTS = 50
N_DIST_CELLS = 2000
N_SUBSAMPLES = 5
MIN_RELIABILITY = 0.8
CHUNK = 20_000


def apply_cli_overrides(par: dict) -> dict:
    """Allow running any Viash `script.py` directly via `python script.py --arg val`.

    When Viash executes a built component, `sys.argv[1:]` is empty because Viash injects
    resolved parameters directly into `par`. When invoked directly from CLI (e.g. `uv run`),
    this helper parses `--key value` flags into `par` using the types of `par`'s defaults.
    """
    if len(sys.argv) <= 1:
        return par
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for key, default in par.items():
        flag = f"--{key}"
        if isinstance(default, bool):
            parser.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
        elif isinstance(default, int):
            parser.add_argument(flag, type=int, default=default)
        elif isinstance(default, float):
            parser.add_argument(flag, type=float, default=default)
        else:
            parser.add_argument(flag, type=str, default=default)
    parsed = vars(parser.parse_args())
    par.update(parsed)
    return par


# ---------------------------------------------------------------------------
# Normalization & Predictive Count Sampling
# ---------------------------------------------------------------------------


def to_phi(proportions: np.ndarray, median_total: float) -> np.ndarray:
    """Map non-negative expression shares/proportions summing to 1 into phi space."""
    arr = np.clip(np.asarray(proportions, dtype=np.float64), 0.0, None)
    totals = arr.sum(axis=1, keepdims=True)
    scaled = np.divide(arr, totals, out=np.zeros_like(arr), where=totals > 0)
    return np.log1p(scaled * median_total).astype(np.float32)


def counts_to_phi(counts: np.ndarray, median_total: float) -> np.ndarray:
    """Map raw or sampled counts into phi = log1p(counts / sum(counts) * median_total)."""
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum(axis=1, keepdims=True)
    scaled = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
    return np.log1p(scaled * median_total).astype(np.float32)


def sample_nb_phi(
    proportions: np.ndarray,
    library_sizes: np.ndarray,
    median_total: float,
    theta: np.ndarray | None,
    *,
    study_id: str,
    query_id: str,
    method_id: str,
    draw: int,
) -> np.ndarray:
    """Draw one NB(mu, theta) count profile per cell at `library_sizes` and map to phi (`sampled@source`)."""
    key = [
        SAMPLE_BASE_SEED,
        *(zlib.crc32(s.encode()) for s in (study_id, "openproblems", method_id, query_id, "refill", "source", "sampled")),
        int(draw),
    ]
    rng = np.random.default_rng(np.random.SeedSequence(key))
    p = np.clip(np.asarray(proportions, dtype=np.float64), 0.0, None)
    p = np.divide(p, p.sum(axis=1, keepdims=True), out=np.zeros_like(p), where=p.sum(axis=1, keepdims=True) > 0)
    mu = p * np.asarray(library_sizes, dtype=np.float64)[:, None]
    if theta is None:
        counts = rng.poisson(mu).astype(np.float64)
    else:
        th = np.broadcast_to(np.asarray(theta, dtype=np.float64), mu.shape)
        prob = np.clip(th / np.maximum(th + mu, 1e-12), 1e-12, 1.0)
        counts = np.where(mu > 0, rng.negative_binomial(th, prob), 0.0).astype(np.float64)
    return counts_to_phi(counts, median_total)


def train_validation_split(candidates: np.ndarray, seed: int, val_fraction: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 90/10 train/validation split matching SCOPE `store.train_validation_split`."""
    candidates = np.asarray(candidates, dtype=np.int64)
    if len(candidates) < 2:
        return candidates, candidates
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(candidates))
    n_val = max(1, int(round(len(candidates) * val_fraction)))
    n_val = min(n_val, len(candidates) - 1)
    val = np.sort(candidates[perm[:n_val]])
    train = np.sort(candidates[perm[n_val:]])
    return train, val


# ---------------------------------------------------------------------------
# Spatial Graphs & Refill Neighborhoods
# ---------------------------------------------------------------------------


def row_normalize(graph: sp.csr_matrix) -> sp.csr_matrix:
    """Row-normalize a non-negative CSR matrix; empty rows stay zero."""
    graph = graph.tocsr().astype(np.float32, copy=True)
    sums = np.asarray(graph.sum(axis=1)).ravel()
    inv = np.divide(1.0, sums, out=np.zeros_like(sums), where=sums > 0)
    graph.data *= np.repeat(inv, np.diff(graph.indptr))
    return graph


def nearest_neighbors(xy: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(xy)
    if n <= 1 or k <= 0:
        return np.empty((n, 0), dtype=np.float64), np.empty((n, 0), dtype=np.int64)
    k_eff = min(k, n - 1)
    dist, idx = cKDTree(xy).query(xy, k=k_eff + 1, workers=-1)
    is_self = idx == np.arange(n)[:, None]
    is_self[~is_self.any(axis=1), -1] = True
    return dist[~is_self].reshape(n, k_eff), idx[~is_self].reshape(n, k_eff)


def knn_distance_cap(xy: np.ndarray, section: np.ndarray, k: int = 8, quantile: float = KNN_CAP_QUANTILE) -> float:
    parts = []
    for sec in np.unique(section):
        pts = xy[section == sec]
        if len(pts) <= 1:
            continue
        dist, _ = nearest_neighbors(pts, k)
        parts.append(dist[:, -1])
    return float(np.quantile(np.concatenate(parts), quantile)) if parts else 0.0


def delaunay_graph(xy: np.ndarray, max_um: float = DELAUNAY_MAX_UM) -> sp.csr_matrix:
    n = len(xy)
    if n < 2:
        return sp.csr_matrix((n, n), dtype=np.float32)
    if n < 4:
        pairs = np.array(list(cKDTree(xy).query_pairs(max_um)), dtype=np.int64)
        if not len(pairs):
            return sp.csr_matrix((n, n), dtype=np.float32)
        rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
        return sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    simplices = Delaunay(xy).simplices
    edges = np.vstack([simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [0, 2]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    keep = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1) <= max_um
    edges = edges[keep]
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    g = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    g.sum_duplicates()
    g.data[:] = 1.0
    g.sort_indices()
    return g


def gaussian_graph(dist: np.ndarray, idx: np.ndarray) -> sp.csr_matrix:
    n, k = idx.shape
    weight = np.exp(-(dist**2) / (2.0 * GAUSSIAN_BANDWIDTH_UM**2)).astype(np.float32)
    keep = (weight > GAUSSIAN_CUTOFF).ravel()
    rows = np.repeat(np.arange(n, dtype=np.int32), k)[keep]
    cols = idx.ravel().astype(np.int32)[keep]
    g = sp.csr_matrix((weight.ravel()[keep], (rows, cols)), shape=(n, n))
    g.sort_indices()
    return g


def build_section_training_graph(
    graph_name: str,
    xy: np.ndarray,
    section: np.ndarray,
    excluded: np.ndarray | None = None,
    *,
    cap: float | None = None,
) -> sp.csr_matrix:
    """Build `knn8`, `delaunay200`, or `gauss_k200` per section on `~excluded` cells."""
    n_cells = len(xy)
    removed = np.zeros(n_cells, dtype=bool) if excluded is None else np.asarray(excluded, dtype=bool)
    blocks: list[tuple[np.ndarray, sp.csr_matrix]] = []

    for sec in np.unique(section):
        kept = np.flatnonzero((section == sec) & (~removed))
        m = len(kept)
        if m <= 1:
            continue
        pts = xy[kept]
        if graph_name == "knn8":
            dist, idx = nearest_neighbors(pts, 8)
            k_eff = idx.shape[1]
            r_loc = np.repeat(np.arange(m, dtype=np.int32), k_eff)
            c_loc = idx.ravel().astype(np.int32)
            if cap is not None:
                ok = dist.ravel() <= cap
                r_loc, c_loc = r_loc[ok], c_loc[ok]
            block = sp.csr_matrix((np.ones(len(r_loc), dtype=np.float32), (r_loc, c_loc)), shape=(m, m))
        elif graph_name == "gauss_k200":
            dist, idx = nearest_neighbors(pts, 200)
            block = gaussian_graph(dist, idx)
        elif graph_name == "delaunay200":
            block = delaunay_graph(pts, DELAUNAY_MAX_UM)
        else:
            raise ValueError(f"Unsupported graph_name: {graph_name!r}")
        block.sort_indices()
        blocks.append((kept, block))

    lengths = np.zeros(n_cells, dtype=np.int64)
    for kept, block in blocks:
        lengths[kept] = np.diff(block.indptr)
    indptr = np.concatenate([[0], np.cumsum(lengths)])
    indices = np.empty(indptr[-1], dtype=np.int32)
    data = np.empty(indptr[-1], dtype=np.float32)
    for kept, block in blocks:
        if block.nnz == 0:
            continue
        rows = np.repeat(kept, np.diff(block.indptr))
        offset = np.arange(block.nnz) - np.repeat(block.indptr[:-1], np.diff(block.indptr))
        pos = indptr[rows] + offset
        indices[pos] = kept[block.indices]
        data[pos] = block.data.astype(np.float32, copy=False)
    out = sp.csr_matrix((data, indices, indptr.astype(np.int32)), shape=(n_cells, n_cells))
    out.sort_indices()
    return out


def refill_query_neighborhoods(
    graph_name: str,
    query_xy: np.ndarray,
    query_section: np.ndarray,
    train_xy: np.ndarray,
    train_section: np.ndarray,
    train_excluded: np.ndarray,
    *,
    cap: float | None = None,
) -> sp.csr_matrix:
    """Build `refill` neighbor rows `(len(query_xy), len(train_xy))` into non-excluded `train` cells.

    Works identically for both target anchor coordinates (`test.obsm['spatial']`) and
    source cell own coordinates (`test.obsm['spatial_source']`); because `train_excluded`
    masks all `query_cell_type` rows in `train`, self-edges on source cells are automatically
    prevented as well!
    """
    n_q = len(query_xy)
    n_t = len(train_xy)
    query_xy = np.asarray(query_xy, dtype=np.float64)[:, :2]
    train_xy = np.asarray(train_xy, dtype=np.float64)[:, :2]
    train_excluded = np.asarray(train_excluded, dtype=bool)

    all_rows, all_cols, all_data = [], [], []
    for sec in np.unique(query_section):
        q_pos = np.flatnonzero(query_section == sec)
        kept = np.flatnonzero((train_section == sec) & (~train_excluded))
        if not len(q_pos) or not len(kept):
            continue
        q_pts = query_xy[q_pos]
        # Deduplicate repeated anchor coordinates within the section
        uniq_pts, inv = np.unique(q_pts, axis=0, return_inverse=True)
        inv = inv.ravel()
        kept_pts = train_xy[kept]

        if graph_name == "knn8":
            k_eff = min(8, len(kept))
            dist, idx = cKDTree(kept_pts).query(uniq_pts, k=k_eff, workers=-1)
            if k_eff == 1:
                dist, idx = dist[:, None], idx[:, None]
            u_rows = np.repeat(np.arange(len(uniq_pts), dtype=np.int64), k_eff)
            u_cols = kept[idx.ravel()]
            if cap is not None:
                ok = dist.ravel() <= cap
                u_rows, u_cols = u_rows[ok], u_cols[ok]
            uniq_block = sp.csr_matrix(
                (np.ones(len(u_rows), dtype=np.float32), (u_rows, u_cols)),
                shape=(len(uniq_pts), n_t),
            )
        elif graph_name == "gauss_k200":
            k_eff = min(200, len(kept))
            dist, idx = cKDTree(kept_pts).query(uniq_pts, k=k_eff, workers=-1)
            if k_eff == 1:
                dist, idx = dist[:, None], idx[:, None]
            weight = np.exp(-(dist**2) / (2.0 * GAUSSIAN_BANDWIDTH_UM**2)).astype(np.float32)
            ok = (weight > GAUSSIAN_CUTOFF).ravel()
            u_rows = np.repeat(np.arange(len(uniq_pts), dtype=np.int64), k_eff)[ok]
            u_cols = kept[idx.ravel()[ok]]
            u_data = weight.ravel()[ok]
            uniq_block = sp.csr_matrix((u_data, (u_rows, u_cols)), shape=(len(uniq_pts), n_t))
        elif graph_name == "delaunay200":
            n_kept = len(kept_pts)
            pts = np.vstack([kept_pts, uniq_pts])
            if len(pts) < 4:
                lists = cKDTree(kept_pts).query_ball_point(uniq_pts, r=DELAUNAY_MAX_UM)
                u_rows = np.repeat(np.arange(len(uniq_pts), dtype=np.int64), [len(x) for x in lists])
                u_cols = np.concatenate([kept[x] for x in lists]) if len(u_rows) else np.empty(0, dtype=np.int64)
            else:
                simplices = Delaunay(pts).simplices
                edges = np.vstack([simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [0, 2]]])
                edges = np.unique(np.sort(edges, axis=1), axis=0)
                u, v = edges[:, 0], edges[:, 1]
                cross = (u < n_kept) & (v >= n_kept)
                u, v = u[cross], v[cross]
                if len(u):
                    keep_len = np.linalg.norm(pts[u] - pts[v], axis=1) <= DELAUNAY_MAX_UM
                    u_rows = (v[keep_len] - n_kept).astype(np.int64)
                    u_cols = kept[u[keep_len]].astype(np.int64)
                else:
                    u_rows = np.empty(0, dtype=np.int64)
                    u_cols = np.empty(0, dtype=np.int64)
            uniq_block = sp.csr_matrix(
                (np.ones(len(u_rows), dtype=np.float32), (u_rows, u_cols)),
                shape=(len(uniq_pts), n_t),
            )
            uniq_block.sum_duplicates()
            uniq_block.data[:] = 1.0
        else:
            raise ValueError(f"Unsupported graph_name: {graph_name!r}")

        expanded = uniq_block[inv].tocsr()
        e_rows = q_pos[np.repeat(np.arange(len(q_pos), dtype=np.int64), np.diff(expanded.indptr))]
        all_rows.append(e_rows)
        all_cols.append(expanded.indices.astype(np.int64))
        all_data.append(expanded.data.astype(np.float32))

    if not all_rows:
        return sp.csr_matrix((n_q, n_t), dtype=np.float32)
    out = sp.csr_matrix(
        (np.concatenate(all_data), (np.concatenate(all_rows), np.concatenate(all_cols))),
        shape=(n_q, n_t),
    )
    out.sort_indices()
    return out


# ---------------------------------------------------------------------------
# Leakage-Free Query Masks, Anchor Eligibility & Splits (for `process_dataset`)
# ---------------------------------------------------------------------------


def compute_query_masks(
    cell_type: np.ndarray,
    context: np.ndarray,
    xy: np.ndarray,
    section: np.ndarray,
    focal_cell_type: str,
    source_context: str,
    target_context: str,
    *,
    buffer_um: float = LEAKAGE_BUFFER_UM,
) -> dict[str, np.ndarray]:
    """Build leakage-free `is_source`, `is_target`, and `holdout` boolean masks."""
    of_type = cell_type == focal_cell_type
    is_target = of_type & (context == target_context)
    is_unannotated_focal = of_type & np.isin(context, [UNANNOTATED_CONTEXT, AMBIGUOUS_CONTEXT])

    dist = np.full(len(xy), np.inf, dtype=np.float64)
    for sec in np.unique(section):
        in_sec = section == sec
        in_tgt = in_sec & (context == target_context)
        if not in_tgt.any():
            continue
        rows = np.flatnonzero(in_sec)
        dist[rows] = cKDTree(xy[in_tgt]).query(xy[rows], k=1, workers=-1)[0]

    in_buffer = of_type & (~is_target) & (dist <= buffer_um) if buffer_um > 0 else np.zeros(len(xy), dtype=bool)
    holdout = is_target | is_unannotated_focal | in_buffer
    is_source = of_type & (context == source_context) & (~in_buffer)
    return {"is_source": is_source, "is_target": is_target, "holdout": holdout}


def eligible_target_anchors(
    xy: np.ndarray,
    section: np.ndarray,
    target_indices: np.ndarray,
    excluded: np.ndarray,
    min_neighbors: int = MIN_NEIGHBORS,
) -> np.ndarray:
    """Target cells with >= `min_neighbors` non-excluded neighbors across reference graphs."""
    target_indices = np.sort(np.asarray(target_indices, dtype=np.int64))
    if not len(target_indices):
        return target_indices
    min_rem = np.full(len(target_indices), np.iinfo(np.int32).max, dtype=np.int32)
    pos_map = pd.Series(np.arange(len(target_indices), dtype=np.int32), index=target_indices)

    for sec in np.unique(section[target_indices]):
        sec_rows = np.flatnonzero(section == sec)
        pts = xy[sec_rows]
        t_in_sec = np.intersect1d(target_indices, sec_rows, assume_unique=True)
        local_t = np.searchsorted(sec_rows, t_in_sec)
        local_excl = excluded[sec_rows]

        dist, idx = nearest_neighbors(pts, 200)
        k_max = idx.shape[1]
        k8, k10, k50 = min(8, k_max), min(10, k_max), min(50, k_max)

        rem_knn8 = (~local_excl[idx[local_t, :k8]]).sum(axis=1)
        rem_knn10 = (~local_excl[idx[local_t, :k10]]).sum(axis=1)
        w50 = np.exp(-(dist[local_t, :k50] ** 2) / (2.0 * GAUSSIAN_BANDWIDTH_UM**2)) > GAUSSIAN_CUTOFF
        rem_g50 = (w50 & (~local_excl[idx[local_t, :k50]])).sum(axis=1)
        w200 = np.exp(-(dist[local_t] ** 2) / (2.0 * GAUSSIAN_BANDWIDTH_UM**2)) > GAUSSIAN_CUTOFF
        rem_g200 = (w200 & (~local_excl[idx[local_t]])).sum(axis=1)

        del_g = delaunay_graph(pts, DELAUNAY_MAX_UM)[local_t]
        kept_del = np.concatenate([[0], np.cumsum(~local_excl[del_g.indices])])
        rem_del = kept_del[del_g.indptr[1:]] - kept_del[del_g.indptr[:-1]]

        sec_min = np.minimum.reduce([rem_knn8, rem_knn10, rem_g50, rem_g200, rem_del])
        min_rem[pos_map.loc[t_in_sec].to_numpy()] = sec_min

    return target_indices[min_rem >= min_neighbors]


def draw_anchors(
    source: np.ndarray,
    eligible: np.ndarray,
    section: np.ndarray,
    study_id: str,
    query_id: str,
    n_draws: int = N_DRAWS,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically sample `n_draws` eligible same-section anchors per source cell."""
    source, eligible = np.sort(source), np.sort(eligible)
    retained = source[np.isin(section[source], np.unique(section[eligible]))]
    anchors = np.empty((n_draws, len(retained)), dtype=np.int64)
    for draw in range(n_draws):
        key = [ANCHOR_BASE_SEED, zlib.crc32(study_id.encode()), zlib.crc32(query_id.encode()), draw]
        rng = np.random.default_rng(np.random.SeedSequence(key))
        for sec in np.unique(section[retained]):
            members = np.flatnonzero(section[retained] == sec)
            pool = eligible[section[eligible] == sec]
            anchors[draw, members] = rng.choice(pool, size=len(members), replace=True)
    return retained, anchors


# ---------------------------------------------------------------------------
# Spatial-Tile A/B Splits (400 um tiles, 5 repeats)
# ---------------------------------------------------------------------------


def _greedy_tile_halves(counts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    half = np.empty(len(counts), dtype=np.int8)
    totals = [0, 0]
    for tile in rng.permutation(len(counts)):
        if totals[HALF_A] == totals[HALF_B]:
            chosen = int(rng.integers(2))
        else:
            chosen = HALF_A if totals[HALF_A] < totals[HALF_B] else HALF_B
        half[tile] = chosen
        totals[chosen] += int(counts[tile])
    return half


def _split_one_population(
    xy: np.ndarray,
    rng: np.random.Generator,
    tile_um: float = TILE_UM,
    min_tiles_per_half: int = MIN_TILES_PER_HALF,
    min_cells_per_half: int = MIN_CELLS_PER_HALF,
) -> tuple[np.ndarray, str]:
    n = len(xy)
    if n // 2 < min_cells_per_half:
        return np.full(n, UNSPLIT, dtype=np.int8), "none"
    if tile_um > 0:
        offset = rng.uniform(0.0, tile_um, size=2)
        keys = np.floor((np.asarray(xy, dtype=np.float64) + offset) / tile_um).astype(np.int64)
        _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        if len(counts) >= 2 * min_tiles_per_half:
            for _ in range(MAX_SPLIT_ATTEMPTS):
                th = _greedy_tile_halves(counts, rng)
                n_a, n_b = int(counts[th == HALF_A].sum()), int(counts[th == HALF_B].sum())
                t_a, t_b = int((th == HALF_A).sum()), int((th == HALF_B).sum())
                if (
                    max(n_a, n_b) > 0
                    and abs(n_a - n_b) / max(n_a, n_b) <= SPLIT_TOLERANCE
                    and min(t_a, t_b) >= min_tiles_per_half
                    and min(n_a, n_b) >= min_cells_per_half
                ):
                    return th[inv].astype(np.int8), "tile"
    half = np.full(n, HALF_B, dtype=np.int8)
    half[rng.permutation(n)[: n // 2]] = HALF_A
    return half, "cell"


def build_solution_splits(
    xy: np.ndarray,
    section_names_arr: np.ndarray,
    all_section_categories: list[str],
    is_source_in_sol: np.ndarray,
    study_id: str,
    query_id: str,
    *,
    tile_um: float = TILE_UM,
    n_repeats: int = N_REPEATS,
    min_tiles_per_half: int = MIN_TILES_PER_HALF,
    min_cells_per_half: int = MIN_CELLS_PER_HALF,
) -> tuple[np.ndarray, dict[str, str]]:
    """Compute `(n_sol_obs, n_repeats)` int8 half matrix and `split_kinds` dict matching `splits.py`."""
    n_sol = len(xy)
    halves = np.full((n_sol, n_repeats), UNSPLIT, dtype=np.int8)
    kinds: dict[str, str] = {}
    sec_to_code = {name: i for i, name in enumerate(all_section_categories)}

    src_secs = set(section_names_arr[is_source_in_sol])
    tgt_secs = set(section_names_arr[~is_source_in_sol])
    shared_secs = sorted(src_secs & tgt_secs, key=lambda s: sec_to_code[s])

    for sec_name in shared_secs:
        sec_code = sec_to_code[sec_name]
        for repeat in range(n_repeats):
            for pop_idx, (pop_name, pop_mask) in enumerate(
                (("source", is_source_in_sol), ("target", ~is_source_in_sol))
            ):
                rows = np.flatnonzero(pop_mask & (section_names_arr == sec_name))
                seed_key = [
                    SPLIT_BASE_SEED,
                    zlib.crc32(study_id.encode()),
                    zlib.crc32(query_id.encode()),
                    int(sec_code),
                    int(repeat),
                    int(pop_idx),
                    int(round(tile_um * 1000)),
                ]
                rng = np.random.default_rng(np.random.SeedSequence(seed_key))
                h, kind = _split_one_population(
                    xy[rows],
                    rng,
                    tile_um=tile_um,
                    min_tiles_per_half=min_tiles_per_half,
                    min_cells_per_half=min_cells_per_half,
                )
                halves[rows, repeat] = h
                kinds[f"{sec_name}|{repeat}|{pop_name}"] = kind
    return halves, kinds


# ---------------------------------------------------------------------------
# Evaluation Metrics (Energy Distance in PCA-50, RMSE, Split-Control Pearson Delta)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrozenPCA:
    mean: np.ndarray
    components: np.ndarray  # (n_genes, n_components)

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        dense = np.clip(np.asarray(matrix, dtype=np.float64), 0.0, None)
        return (dense - self.mean) @ self.components


def exact_energy_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Unbiased Székely-Rizzo energy distance `2 E||X-Y|| - E||X-X'|| - E||Y-Y'||`."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    nx, ny = len(x), len(y)
    xx = np.einsum("ij,ij->i", x, x)
    yy = np.einsum("ij,ij->i", y, y)
    d_xy = np.sqrt(np.maximum(xx[:, None] + yy[None, :] - 2.0 * (x @ y.T), 0.0))
    d_xx = np.sqrt(np.maximum(xx[:, None] + xx[None, :] - 2.0 * (x @ x.T), 0.0))
    d_yy = np.sqrt(np.maximum(yy[:, None] + yy[None, :] - 2.0 * (y @ y.T), 0.0))
    np.fill_diagonal(d_xx, 0.0)
    np.fill_diagonal(d_yy, 0.0)
    term_xx = d_xx.sum() / (nx * (nx - 1)) if nx > 1 else 0.0
    term_yy = d_yy.sum() / (ny * (ny - 1)) if ny > 1 else 0.0
    return float(2.0 * d_xy.mean() - term_xx - term_yy)


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman_brown(r: float) -> float:
    return float(2.0 * r / (1.0 + r)) if np.isfinite(r) and r > -1.0 else float("nan")


def technical_duplicate_witness(solution_adata) -> str:
    """Compute a SHA-256 digest over held-out target raw counts in `solution_adata`.

    Only `control_methods` and `metrics` receive `input_solution`; regular benchmark
    `methods` receive only `input_train` and `input_test` (with held-out target cells
    physically stripped). Requiring this witness prevents any method without `input_solution`
    from triggering positive-control (`T_B` vs `T_A`) scoring.
    """
    pop = solution_adata.obs["population"].astype(str).to_numpy()
    tgt_rows = np.flatnonzero(pop == "target")
    order = np.argsort(solution_adata.obs_names.astype(str).to_numpy()[tgt_rows], kind="mergesort")
    rows = tgt_rows[order]
    counts = solution_adata.layers["counts"]
    tgt_counts = counts[rows].tocsr() if sp.issparse(counts) else sp.csr_matrix(counts[rows])
    tgt_counts = tgt_counts.copy()
    tgt_counts.sort_indices()
    tgt_counts.eliminate_zeros()

    hasher = hashlib.sha256()
    hasher.update(b"technical_duplicate_v1\0")
    hasher.update(str(solution_adata.uns.get("dataset_id", "")).encode("utf-8") + b"\0")
    hasher.update(np.asarray(tgt_counts.shape, dtype="<i8").tobytes())
    hasher.update(np.asarray(tgt_counts.indptr, dtype="<i8").tobytes())
    hasher.update(np.asarray(tgt_counts.indices, dtype="<i4").tobytes())
    hasher.update(np.asarray(tgt_counts.data, dtype="<i8").tobytes())
    return hasher.hexdigest()


def evaluate_predictions(
    solution_adata,
    prediction_adata,
    metrics_to_compute: tuple[str, ...] = ("energy_distance", "rmse", "pearson_delta"),
) -> dict[str, float]:
    """Compute exact SCOPE Round 4 metrics across repeats, orientations, sections, and draws.

    Aggregation order matches `plans/task1_evaluation.md` §7 (`aggregate.py`):
      1. Per `(section, repeat, orientation, draw)`, score prediction of `S_2` against `T_A`
         (or `T_B` directly when a verified `input_solution` witness from `technical_duplicate` is present).
      2. Apply the `0.8` section reliability gate to `pearson_delta` using the section's
         mean split-half Spearman-Brown reliability across its evaluations.
      3. Average evaluations and anchor draws within each section, then average across sections.
    """
    sol_phi = solution_adata.layers["normalized"]
    if sp.issparse(sol_phi):
        sol_phi = sol_phi.tocsr()
    pop = solution_adata.obs["population"].astype(str).to_numpy()
    sec = solution_adata.obs["section_id"].astype(str).to_numpy()
    halves = np.asarray(solution_adata.obsm["split_halves"], dtype=np.int8)
    kinds = json.loads(solution_adata.uns["split_kinds_json"])
    study_id = str(solution_adata.uns["study_id"])
    query_id = str(solution_adata.uns["query_id"])
    n_repeats = int(solution_adata.uns["n_repeats"])
    n_draws = int(solution_adata.uns["n_draws"])
    min_reliability = float(solution_adata.uns.get("min_reliability", MIN_RELIABILITY))
    pca = FrozenPCA(
        mean=np.asarray(solution_adata.var["pca50_mean"], dtype=np.float64),
        components=np.asarray(solution_adata.varm["pca50_components"], dtype=np.float64),
    )

    if "control_mode" in prediction_adata.uns:
        raise ValueError("Unsupported prediction.uns['control_mode']; oracle-bypass flags are disallowed.")
    witness = prediction_adata.uns.get("_technical_duplicate_witness")
    if witness is not None:
        expected_witness = technical_duplicate_witness(solution_adata)
        if not hmac.compare_digest(str(witness), expected_witness):
            raise ValueError("Invalid technical_duplicate witness: prediction was not derived from input_solution.")
        is_tech_dup = True
    else:
        is_tech_dup = False

    pred_matrix = prediction_adata.layers["prediction"]
    if sp.issparse(pred_matrix):
        pred_matrix = pred_matrix.toarray()
    pred_matrix = np.clip(np.asarray(pred_matrix, dtype=np.float64), 0.0, None)
    pred_src_ids = prediction_adata.obs["source_cell_id"].astype(str).to_numpy()
    pred_draws = prediction_adata.obs["draw"].astype(int).to_numpy()

    # Map each draw `d` -> dict/Series from source_cell_id -> row in pred_matrix
    sol_obs_names = solution_adata.obs_names.astype(str).to_numpy()
    draw_maps: dict[int, pd.Series] = {}
    if not is_tech_dup:
        for d in range(n_draws):
            mask_d = pred_draws == d
            draw_maps[d] = pd.Series(np.flatnonzero(mask_d), index=pred_src_ids[mask_d])

    need_ed = "energy_distance" in metrics_to_compute
    need_rmse = "rmse" in metrics_to_compute
    need_mse = "mse" in metrics_to_compute
    need_pd = "pearson_delta" in metrics_to_compute

    sec_reliabilities: dict[str, list[float]] = {}
    sec_scores: dict[str, dict[str, list[float]]] = {}

    for sec_name in sorted(set(sec)):
        src_sec_rows = np.flatnonzero((pop == "source") & (sec == sec_name))
        tgt_sec_rows = np.flatnonzero((pop == "target") & (sec == sec_name))
        if not len(src_sec_rows) or not len(tgt_sec_rows):
            continue

        for repeat in range(n_repeats):
            k_src = kinds.get(f"{sec_name}|{repeat}|source", "none")
            k_tgt = kinds.get(f"{sec_name}|{repeat}|target", "none")
            if "none" in (k_src, k_tgt):
                continue

            h_src = halves[src_sec_rows, repeat]
            h_tgt = halves[tgt_sec_rows, repeat]

            for orientation in (0, 1):
                a, b = (0, 1) if orientation == 0 else (1, 0)
                s1_rows = src_sec_rows[h_src == a]
                s2_rows = src_sec_rows[h_src == b]
                ta_rows = tgt_sec_rows[h_tgt == a]
                tb_rows = tgt_sec_rows[h_tgt == b]

                s1_mat = np.clip(
                    sol_phi[s1_rows].toarray() if sp.issparse(sol_phi) else sol_phi[s1_rows], 0.0, None
                ).astype(np.float64)
                s2_mat = np.clip(
                    sol_phi[s2_rows].toarray() if sp.issparse(sol_phi) else sol_phi[s2_rows], 0.0, None
                ).astype(np.float64)
                ta_mat = np.clip(
                    sol_phi[ta_rows].toarray() if sp.issparse(sol_phi) else sol_phi[ta_rows], 0.0, None
                ).astype(np.float64)
                tb_mat = np.clip(
                    sol_phi[tb_rows].toarray() if sp.issparse(sol_phi) else sol_phi[tb_rows], 0.0, None
                ).astype(np.float64)

                s1_mean = s1_mat.mean(axis=0)
                s2_mean = s2_mat.mean(axis=0)
                ta_mean = ta_mat.mean(axis=0)
                tb_mean = tb_mat.mean(axis=0)

                delta_true = ta_mean - s1_mean
                rel = spearman_brown(pearson_corr(delta_true, tb_mean - s2_mean))
                sec_reliabilities.setdefault(sec_name, []).append(rel)
                sec_bucket = sec_scores.setdefault(sec_name, {m: [] for m in metrics_to_compute})

                # Subsampling matches `scoring.Evaluation` seed and order exactly
                seed = [
                    zlib.crc32(str(p).encode())
                    for p in (study_id, query_id, sec_name, repeat, orientation)
                ]
                rng = np.random.default_rng(seed)
                n_sub = int(min(N_DIST_CELLS, len(s2_rows), len(ta_rows), len(tb_rows)))
                sub_s2 = [np.sort(rng.choice(len(s2_rows), n_sub, replace=False)) for _ in range(N_SUBSAMPLES)]
                sub_tb = [np.sort(rng.choice(len(tb_rows), n_sub, replace=False)) for _ in range(N_SUBSAMPLES)]
                sub_ta = [np.sort(rng.choice(len(ta_rows), n_sub, replace=False)) for _ in range(N_SUBSAMPLES)]
                truth_embs = [pca.transform(ta_mat[r]) for r in sub_ta] if need_ed else []

                if is_tech_dup:
                    if need_ed:
                        eds = [
                            exact_energy_distance(truth_embs[i], pca.transform(tb_mat[sub_tb[i]]))
                            for i in range(N_SUBSAMPLES)
                        ]
                        sec_bucket["energy_distance"].append(float(np.mean(eds)))
                    if need_rmse:
                        sec_bucket["rmse"].append(float(np.sqrt(np.mean((tb_mean - ta_mean) ** 2))))
                    if need_mse:
                        sec_bucket["mse"].append(float(np.mean((tb_mean - ta_mean) ** 2)))
                    if need_pd:
                        delta_dup = tb_mean - s2_mean
                        pd_val = 0.0 if np.ptp(delta_dup) == 0 else pearson_corr(delta_true, delta_dup)
                        sec_bucket["pearson_delta"].append(pd_val)
                else:
                    s2_ids = sol_obs_names[s2_rows]
                    for d in range(n_draws):
                        p_rows = draw_maps[d].loc[s2_ids].to_numpy()
                        pred_s2 = pred_matrix[p_rows]
                        pred_mean = pred_s2.mean(axis=0)
                        if need_ed:
                            eds = [
                                exact_energy_distance(truth_embs[i], pca.transform(pred_s2[sub_s2[i]]))
                                for i in range(N_SUBSAMPLES)
                            ]
                            sec_bucket["energy_distance"].append(float(np.mean(eds)))
                        if need_rmse:
                            sec_bucket["rmse"].append(float(np.sqrt(np.mean((pred_mean - ta_mean) ** 2))))
                        if need_mse:
                            sec_bucket["mse"].append(float(np.mean((pred_mean - ta_mean) ** 2)))
                        if need_pd:
                            delta_pred = pred_mean - s2_mean
                            # Note (agreed with user, marked TODO in control_methods/no_change):
                            # define pearson_delta = 0.0 when delta_pred == 0 so `no_change` has a
                            # finite lower-bound control score in OpenProblems' QC pipeline.
                            if np.ptp(delta_pred) == 0:
                                pd_val = 0.0
                            else:
                                pd_val = pearson_corr(delta_true, delta_pred)
                            sec_bucket["pearson_delta"].append(pd_val)

    import json as _json  # keep local namespace clean
    _ = _json

    results: dict[str, float] = {}
    for m in metrics_to_compute:
        per_sec_means = []
        for sec_name, bucket in sec_scores.items():
            if m == "pearson_delta":
                mean_rel = float(np.nanmean(sec_reliabilities.get(sec_name, [np.nan])))
                if not np.isfinite(mean_rel) or mean_rel < min_reliability:
                    continue
            vals = [v for v in bucket[m] if np.isfinite(v)]
            if vals:
                per_sec_means.append(float(np.mean(vals)))
        results[m] = float(np.mean(per_sec_means)) if per_sec_means else float("nan")
    return results
