from pathlib import Path
import random
import sys

import anndata as ad
import cellina
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scvi
import torch

## VIASH START
par = {
    "input_train": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/train.anndata.zarr",
    "input_test": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/test.anndata.zarr",
    "output": "prediction.anndata.zarr",
    "max_epochs": 100,
    "seed": 0,
}
meta = {
    "name": "cellina",
    "resources_dir": str(Path(__file__).resolve().parents[2] / "shared"),
}
## VIASH END

_here = Path(__file__).resolve()
for candidate in (meta.get("resources_dir"), str(_here.parents[2] / "shared") if len(_here.parents) > 2 else None):
    if candidate and candidate not in sys.path:
        sys.path.insert(0, candidate)

from spatial_context_utils import (  # noqa: E402
    apply_cli_overrides,
    build_section_training_graph,
    refill_query_neighborhoods,
    row_normalize,
    sample_nb_phi,
    train_validation_split,
)

par = apply_cli_overrides(par)
seed = int(par["seed"])
if hasattr(cellina, "seed_everything"):
    cellina.seed_everything(seed)
else:
    scvi.settings.seed = seed
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")

train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])

focal_ct = str(train.uns["query_cell_type"])
study_id = str(train.uns["study_id"])
query_id = str(train.uns["query_id"])
median_total = float(train.uns["median_total"])

tr_xy = np.asarray(train.obsm["spatial"], dtype=np.float64)[:, :2]
tr_sec = train.obs["section_id"].astype(str).to_numpy()
tr_ct = train.obs["cell_type"].astype(str).to_numpy()
tr_ctx = train.obs["context"].astype(str).to_numpy()
of_type = tr_ct == focal_ct

tr_counts = train.layers["counts"].tocsr() if sp.issparse(train.layers["counts"]) else sp.csr_matrix(train.layers["counts"])
tr_phi = train.layers["normalized"].tocsr() if sp.issparse(train.layers["normalized"]) else sp.csr_matrix(train.layers["normalized"])

train_g = build_section_training_graph("gauss_k200", tr_xy, tr_sec)
norm_g = row_normalize(train_g)
spatial_x = np.empty((train.n_obs, train.n_vars), dtype=np.float32)
for start in range(0, train.n_obs, 8192):
    spatial_x[start : start + 8192] = (norm_g[start : start + 8192] @ tr_phi).toarray().astype(np.float32)

sec_cats = sorted(set(tr_sec))
ct_cats = sorted(set(tr_ct))
ctx_cats = sorted(set(tr_ctx))

obs_df = pd.DataFrame(
    {
        "section": pd.Categorical(tr_sec, categories=sec_cats),
        "cell_type": pd.Categorical(tr_ct, categories=ct_cats),
        "context": pd.Categorical(tr_ctx, categories=ctx_cats),
    },
    index=train.obs_names.astype(str),
)
fit_adata = ad.AnnData(
    X=tr_counts.astype(np.float32),
    obs=obs_df,
    var=pd.DataFrame(index=train.var_names.astype(str)),
    obsm={"spatial_x": spatial_x},
)
cellina.Cellina.setup_anndata(
    fit_adata,
    batch_key="section",
    labels_key="cell_type",
    domains_key="context",
    spatial_obsm_key="spatial_x",
)

tr_idx, val_idx = train_validation_split(np.arange(train.n_obs, dtype=np.int64), seed)
model = cellina.Cellina(
    fit_adata,
    n_latent=64,
    use_observed_lib_size=True,
    classifier_lambda=1.0,
    discriminator_lambda=1.0,
    gene_likelihood="nb",
    n_layers=2,
)
accel = "gpu" if torch.cuda.is_available() else "cpu"
model.train(
    max_epochs=int(par["max_epochs"]),
    batch_size=min(2048, max(32, len(tr_idx))),
    check_val_every_n_epoch=1,
    early_stopping=True,
    early_stopping_patience=10,
    early_stopping_monitor="vae_loss_validation",
    accelerator=accel,
    devices=1,
    enable_checkpointing=False,
    enable_progress_bar=False,
    datasplitter_kwargs={"external_indexing": [tr_idx, val_idx, np.empty(0, dtype=np.int64)]},
    plan_kwargs={"lr": 1e-3, "normalize_losses": True},
)

theta = np.exp(model.module.px_r.detach().cpu().numpy().astype(np.float64))

te_sec = test.obs["section_id"].astype(str).to_numpy()
te_draws = test.obs["draw"].to_numpy(dtype=np.int64)
te_totals = test.obs["n_counts_modeled_genes"].to_numpy(dtype=np.float64)
te_counts = test.layers["counts"].tocsr() if sp.issparse(test.layers["counts"]) else sp.csr_matrix(test.layers["counts"])

tgt_rows = row_normalize(
    refill_query_neighborhoods("gauss_k200", test.obsm["spatial"], te_sec, tr_xy, tr_sec, of_type)
)

proportions = np.empty((test.n_obs, test.n_vars), dtype=np.float32)
src_ctx = str(train.uns["source_context"])
for start in range(0, test.n_obs, 50_000):
    sl = slice(start, min(start + 50_000, test.n_obs))
    n_chunk = sl.stop - sl.start
    q_obs = pd.DataFrame(
        {
            "section": pd.Categorical(te_sec[sl], categories=sec_cats),
            "cell_type": pd.Categorical([focal_ct] * n_chunk, categories=ct_cats),
            "context": pd.Categorical([src_ctx] * n_chunk, categories=ctx_cats),
        },
        index=test.obs_names.astype(str)[sl],
    )
    q_adata = ad.AnnData(
        X=te_counts[sl].astype(np.float32),
        obs=q_obs,
        var=pd.DataFrame(index=train.var_names.astype(str)),
        obsm={"spatial_x": (tgt_rows[sl] @ tr_phi).toarray().astype(np.float32)},
    )
    proportions[sl] = np.asarray(
        model.get_normalized_expression(adata=q_adata, library_size=1.0, batch_size=2048),
        dtype=np.float32,
    )

# Predictive Negative Binomial draw per anchor draw (`sampled@source` matching SCOPE Round 4)
pred = np.empty((test.n_obs, test.n_vars), dtype=np.float32)
for draw in np.unique(te_draws):
    mask_d = te_draws == draw
    pred[mask_d] = sample_nb_phi(
        proportions[mask_d],
        te_totals[mask_d],
        median_total,
        theta,
        study_id=study_id,
        query_id=query_id,
        method_id="cellina",
        draw=int(draw),
    )

output = ad.AnnData(
    layers={"prediction": pred},
    obs=test.obs[["source_cell_id", "draw"]].copy(),
    var=test.var[[]].copy(),
    uns={
        "dataset_id": str(test.uns["dataset_id"]),
        "normalization_id": str(test.uns["normalization_id"]),
        "method_id": meta["name"],
    },
)
output.write_zarr(par["output"])
