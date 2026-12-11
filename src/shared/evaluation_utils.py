"""Shared evaluation helpers for Task 1: energy distance in frozen PCA-50, RMSE, and
split-control Pearson Delta, matching the SCOPE Round 4 scoring protocol.

Data-preparation helpers (graphs, masks, anchors, splits) live in `spatial_context_utils.py`;
this module only consumes `solution.anndata.zarr` / `prediction.anndata.zarr` pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
import zlib

import numpy as np
import pandas as pd
import scipy.sparse as sp

from spatial_context_utils import MIN_RELIABILITY

N_DIST_CELLS = 2000
N_SUBSAMPLES = 5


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
