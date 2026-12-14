"""Shared context-shift regression pipelines for the ridge and TabICL method pairs.

Both pairs predict a per-cell shift `phi(target anchor neighborhood) - phi(own source
neighborhood)` from `delaunay200` refill neighborhoods and add it to the source expression.
They differ only in the regression features:

- `feature_mode="expression"`: neighborhood-mean phi over all genes
  (projected onto its leading principal axes for TabICL).
- `feature_mode="composition"`: neighborhood cell-type composition fractions.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from spatial_context_utils import (
    CHUNK,
    build_section_training_graph,
    cell_type_onehot,
    refill_query_neighborhoods,
    row_normalize,
    train_validation_split,
)

ALPHAS = np.logspace(-5, 2, 15)

TABICL_BAKED_CKPT = Path("/opt/tabicl/tabicl-regressor-v2-20260212.ckpt")


def _training_views(train) -> tuple[np.ndarray, np.ndarray, np.ndarray, sp.csr_matrix]:
    """Unpack coordinates, sections, focal-type mask, and CSR phi from `train`."""
    focal_ct = str(train.uns["query_cell_type"])
    tr_xy = np.asarray(train.obsm["spatial"], dtype=np.float64)[:, :2]
    tr_sec = train.obs["section_id"].astype(str).to_numpy()
    tr_ct = train.obs["cell_type"].astype(str).to_numpy()
    of_type = tr_ct == focal_ct
    tr_phi = (
        train.layers["normalized"].tocsr()
        if sp.issparse(train.layers["normalized"])
        else sp.csr_matrix(train.layers["normalized"])
    )
    return tr_xy, tr_sec, of_type, tr_phi


def _feature_matrix(train, tr_phi: sp.csr_matrix, feature_mode: str) -> sp.csr_matrix:
    if feature_mode == "expression":
        return tr_phi
    if feature_mode == "composition":
        return cell_type_onehot(train.obs["cell_type"].astype(str).to_numpy())
    raise ValueError(f"Unsupported feature_mode: {feature_mode!r}")


def _source_phi(test) -> np.ndarray:
    phi = test.layers["normalized"]
    return phi.toarray().astype(np.float64) if sp.issparse(phi) else np.asarray(phi, dtype=np.float64)


# ---------------------------------------------------------------------------
# Ridge (closed-form, CPU)
# ---------------------------------------------------------------------------


class Moments:
    def __init__(self, n_features: int, n_targets: int):
        self.n = 0
        self.x = np.zeros(n_features, dtype=np.float64)
        self.y = np.zeros(n_targets, dtype=np.float64)
        self.yy = np.zeros(n_targets, dtype=np.float64)
        self.xx = np.zeros((n_features, n_features), dtype=np.float64)
        self.xy = np.zeros((n_features, n_targets), dtype=np.float64)

    def add(self, x: np.ndarray, y: np.ndarray) -> None:
        self.n += len(x)
        self.x += x.sum(axis=0)
        self.y += y.sum(axis=0)
        self.yy += (y**2).sum(axis=0)
        self.xx += x.T @ x
        self.xy += x.T @ y


def fit_ridge_coefficients(tr: Moments, val: Moments) -> np.ndarray:
    mean_x, mean_y = tr.x / tr.n, tr.y / tr.n
    cov = tr.xx / tr.n - np.outer(mean_x, mean_x)
    scale = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    scale[scale < 1e-8] = 1.0
    cov = cov / np.outer(scale, scale)
    cross = (tr.xy / tr.n - np.outer(mean_x, mean_y)) / scale[:, None]
    values, vectors = np.linalg.eigh(cov)
    projected = vectors.T @ cross

    n = val.n
    v_mean_x = (val.x / n - mean_x) / scale
    v_xx = (
        val.xx / n
        - np.outer(val.x / n, mean_x)
        - np.outer(mean_x, val.x / n)
        + np.outer(mean_x, mean_x)
    ) / np.outer(scale, scale)
    v_xy = (val.xy / n - np.outer(mean_x, val.y / n)) / scale[:, None] - np.outer(v_mean_x, mean_y)
    v_yy = val.yy / n - 2.0 * mean_y * (val.y / n) + mean_y**2
    rot_xx = vectors.T @ v_xx @ vectors
    rot_xy = vectors.T @ v_xy

    errors = [
        float((v_yy - 2.0 * (w * rot_xy).sum(axis=0) + (w * (rot_xx @ w)).sum(axis=0)).mean())
        for w in (projected / (np.clip(values, 0.0, None) + a)[:, None] for a in ALPHAS)
    ]
    best = int(np.argmin(errors))
    weights = vectors @ (projected / (np.clip(values, 0.0, None) + ALPHAS[best])[:, None])
    return weights / scale[:, None]


def predict_ridge_shift(train, test, *, feature_mode: str, seed: int) -> np.ndarray:
    """Fit a validation-selected ridge from neighborhood features to own expression and
    predict `y_src + (ridge(target neighborhood) - ridge(own neighborhood))`."""
    tr_xy, tr_sec, of_type, tr_phi = _training_views(train)
    feat = _feature_matrix(train, tr_phi, feature_mode)

    train_g = build_section_training_graph("delaunay200", tr_xy, tr_sec)
    weights_g = row_normalize(train_g)
    candidates = np.flatnonzero(of_type & (np.diff(train_g.indptr) > 0))
    tr_idx, val_idx = train_validation_split(candidates, seed)

    moments = []
    for split_rows in (tr_idx, val_idx):
        m = Moments(feat.shape[1], train.n_vars)
        for start in range(0, len(split_rows), CHUNK):
            ch = split_rows[start : start + CHUNK]
            x_ch = (weights_g[ch] @ feat).toarray().astype(np.float64)
            y_ch = tr_phi[ch].toarray().astype(np.float64)
            m.add(x_ch, y_ch)
        moments.append(m)
    coef = fit_ridge_coefficients(*moments)

    te_sec = test.obs["section_id"].astype(str).to_numpy()
    own_rows = refill_query_neighborhoods(
        "delaunay200", test.obsm["spatial_source"], te_sec, tr_xy, tr_sec, of_type
    )
    tgt_rows = refill_query_neighborhoods(
        "delaunay200", test.obsm["spatial"], te_sec, tr_xy, tr_sec, of_type
    )
    defined = np.diff(own_rows.indptr) > 0

    own_pred = (row_normalize(own_rows) @ feat).toarray().astype(np.float64) @ coef
    tgt_pred = (row_normalize(tgt_rows) @ feat).toarray().astype(np.float64) @ coef
    shift = tgt_pred - own_pred
    shift[~defined] = 0.0

    return (_source_phi(test) + shift).astype(np.float32)


# ---------------------------------------------------------------------------
# TabICL (tabular in-context regression, GPU)
# ---------------------------------------------------------------------------


def principal_axes(x: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and leading principal axes (rows) matching SCOPE `baselines.principal_axes`."""
    mean = x.mean(axis=0)
    centered = x - mean
    covariance = (centered.T @ centered) / max(len(x) - 1, 1)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1][: min(n_components, *x.shape)]
    return mean, vectors[:, order].T


def make_tabicl_regressor(seed: int, n_estimators: int, batch_size: int):
    from tabicl import TabICLRegressor

    kwargs: dict[str, object] = {
        "n_estimators": n_estimators,
        "batch_size": batch_size,
        "kv_cache": True,
        "random_state": seed,
    }
    env_path = os.environ.get("TABICL_MODEL_PATH")
    if env_path:
        kwargs["model_path"] = env_path
        kwargs["allow_auto_download"] = not Path(env_path).is_file()
    elif TABICL_BAKED_CKPT.is_file():
        kwargs["model_path"] = str(TABICL_BAKED_CKPT)
        kwargs["allow_auto_download"] = False
    if "TABICL_CHECKPOINT_VERSION" in os.environ:
        kwargs["checkpoint_version"] = os.environ["TABICL_CHECKPOINT_VERSION"]
    return TabICLRegressor(**kwargs)


def release_gpu_memory() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def predict_tabicl_shift(
    train,
    test,
    *,
    feature_mode: str,
    n_components: int,
    max_context: int,
    n_estimators: int,
    batch_size: int,
    predict_rows: int,
    seed: int,
) -> np.ndarray:
    """Fit one TabICL regressor per phi principal component on neighborhood features and
    predict `y_src + (tabicl(target neighborhood) - tabicl(own neighborhood))`."""
    tr_xy, tr_sec, of_type, tr_phi = _training_views(train)
    feat = _feature_matrix(train, tr_phi, feature_mode)
    y_src = _source_phi(test)

    train_g = build_section_training_graph("delaunay200", tr_xy, tr_sec)
    weights_g = row_normalize(train_g)
    candidates = np.flatnonzero(of_type & (np.diff(train_g.indptr) > 0))

    if len(candidates) == 0:
        return y_src.astype(np.float32)

    tr_idx, _ = train_validation_split(candidates, seed)
    rng = np.random.default_rng(seed)
    context = np.sort(rng.choice(tr_idx, size=min(max_context, len(tr_idx)), replace=False))

    x_ctx = (weights_g[context] @ feat).toarray().astype(np.float64)
    y_ctx = tr_phi[context].toarray().astype(np.float64)

    y_mean, y_axes = principal_axes(y_ctx, n_components)
    scores = (y_ctx - y_mean) @ y_axes.T
    if feature_mode == "expression":
        x_mean, x_axes = principal_axes(x_ctx, n_components)
        features = ((x_ctx - x_mean) @ x_axes.T).astype(np.float32)

        def project(neigh_means: np.ndarray) -> np.ndarray:
            return ((neigh_means - x_mean) @ x_axes.T).astype(np.float32)
    else:
        features = np.asarray(x_ctx, dtype=np.float32)

        def project(neigh_means: np.ndarray) -> np.ndarray:
            return np.asarray(neigh_means, dtype=np.float32)

    # Deduplicate own source neighborhoods across stacked anchor draws
    te_src_ids = test.obs["source_cell_id"].astype(str).to_numpy()
    te_sec = test.obs["section_id"].astype(str).to_numpy()
    _, first_pos = np.unique(te_src_ids, return_index=True)
    first_pos = np.sort(first_pos)
    src_pos_map = pd.Series(np.arange(len(first_pos), dtype=np.int64), index=te_src_ids[first_pos])
    src_inv = src_pos_map.loc[te_src_ids].to_numpy(dtype=np.int64)

    own_rows_uniq = refill_query_neighborhoods(
        "delaunay200",
        np.asarray(test.obsm["spatial_source"], dtype=np.float64)[first_pos],
        te_sec[first_pos],
        tr_xy,
        tr_sec,
        of_type,
    )
    tgt_rows = refill_query_neighborhoods(
        "delaunay200",
        test.obsm["spatial"],
        te_sec,
        tr_xy,
        tr_sec,
        of_type,
    )
    defined_uniq = np.diff(own_rows_uniq.indptr) > 0
    defined = defined_uniq[src_inv]

    own_feat = project((row_normalize(own_rows_uniq) @ feat).toarray().astype(np.float64))
    tgt_feat = project((row_normalize(tgt_rows) @ feat).toarray().astype(np.float64))
    stacked = np.vstack([own_feat, tgt_feat])
    predicted = np.empty((len(stacked), len(y_axes)), dtype=np.float32)

    for k in range(len(y_axes)):
        model = make_tabicl_regressor(seed, n_estimators, batch_size).fit(features, scores[:, k])
        if predict_rows <= 0 or len(stacked) <= predict_rows:
            predicted[:, k] = np.asarray(model.predict(stacked), dtype=np.float32)
        else:
            for row in range(0, len(stacked), predict_rows):
                predicted[row : row + predict_rows, k] = np.asarray(
                    model.predict(stacked[row : row + predict_rows]),
                    dtype=np.float32,
                )
        del model
        release_gpu_memory()

    y_mean32, y_axes32 = y_mean.astype(np.float32), y_axes.astype(np.float32)
    genes = y_mean32 + predicted @ y_axes32
    n_uniq = len(own_feat)
    own_pred = genes[:n_uniq][src_inv]
    tgt_pred = genes[n_uniq:]
    shift = tgt_pred.astype(np.float64) - own_pred.astype(np.float64)
    shift[~defined] = 0.0
    return (y_src + shift).astype(np.float32)
