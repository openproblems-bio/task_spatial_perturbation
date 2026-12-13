import json
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

## VIASH START
par = {
    "input": "resources_test/common/whole_brain_atlas_test/dataset.anndata.zarr",
    "query_id": "",
    "buffer_um": 200.0,
    "output_train": "train.anndata.zarr",
    "output_test": "test.anndata.zarr",
    "output_solution": "solution.anndata.zarr",
}
meta = {
    "name": "process_dataset",
    "resources_dir": str(Path(__file__).resolve().parents[2] / "shared"),
}
## VIASH END

_here = Path(__file__).resolve()
for candidate in (meta.get("resources_dir"), str(_here.parents[2] / "shared") if len(_here.parents) > 2 else None):
    if candidate and candidate not in sys.path:
        sys.path.insert(0, candidate)

from spatial_context_utils import (  # noqa: E402
    AMBIGUOUS_CONTEXT,
    MIN_CELLS_PER_HALF,
    MIN_RELIABILITY,
    MIN_TILES_PER_HALF,
    N_DRAWS,
    N_REPEATS,
    TILE_UM,
    UNANNOTATED_CONTEXT,
    apply_cli_overrides,
    build_solution_splits,
    compute_query_masks,
    draw_anchors,
    eligible_target_anchors,
    knn_distance_cap,
)

par = apply_cli_overrides(par)

print(f">> Loading common dataset from {par['input']}", flush=True)
adata = ad.read_zarr(par["input"])

queries = json.loads(str(adata.uns["queries_json"]))
if not queries:
    raise ValueError("input.uns['queries_json'] contains no queries")

requested_qid = par.get("query_id") or ""
if requested_qid:
    matched = [q for q in queries if q["query_id"] == requested_qid]
    if not matched:
        valid = [q["query_id"] for q in queries]
        raise ValueError(f"Unknown query_id {requested_qid!r}; valid queries: {valid}")
    q_spec = matched[0]
else:
    q_spec = queries[0]

qid = str(q_spec["query_id"])
focal_ct = str(q_spec["cell_type"])
src_ctx = str(q_spec["source"])
tgt_ctx = str(q_spec["target"])
study_id = str(adata.uns["study_id"])
base_dataset_id = str(adata.uns["dataset_id"])
query_dataset_id = f"{base_dataset_id}__{qid}"
median_total = float(adata.uns["median_total"])
norm_id = str(adata.uns["normalization_id"])
split_tile_um = float(adata.uns.get("split_tile_um", TILE_UM))
min_tiles_per_half = int(adata.uns.get("min_tiles_per_half", MIN_TILES_PER_HALF))
min_cells_per_half = int(adata.uns.get("min_cells_per_half", MIN_CELLS_PER_HALF))
min_reliability = float(adata.uns.get("min_reliability", MIN_RELIABILITY))
collapse_non_query_contexts = bool(adata.uns.get("collapse_non_query_contexts", False))

print(f">> Building Task 1 query {query_dataset_id} ({focal_ct}: {src_ctx} -> {tgt_ctx})", flush=True)

cell_type = adata.obs["cell_type"].astype(str).to_numpy()
context = adata.obs["context"].astype(str).to_numpy()
section_names = adata.obs["section_id"].astype(str).to_numpy()
subject_names = adata.obs["subject_id"].astype(str).to_numpy()
all_sections = sorted(set(section_names))
sec_to_code = {s: i for i, s in enumerate(all_sections)}
section_codes = np.array([sec_to_code[s] for s in section_names], dtype=np.int32)
xy = np.asarray(adata.obsm["spatial"], dtype=np.float64)[:, :2]

counts = adata.layers["counts"]
phi = adata.layers["normalized"]
if sp.issparse(counts):
    counts = counts.tocsr().astype(np.int32)
if sp.issparse(phi):
    phi = phi.tocsr().astype(np.float32)

masks = compute_query_masks(
    cell_type,
    context,
    xy,
    section_codes,
    focal_ct,
    src_ctx,
    tgt_ctx,
    buffer_um=float(par["buffer_um"]),
)
holdout = masks["holdout"]
target_cells = np.flatnonzero(masks["is_target"])

frozen_map = adata.uns.get("frozen_anchors", {})
if isinstance(frozen_map, dict) and qid in frozen_map and float(par["buffer_um"]) == 200.0:
    arr = np.asarray(frozen_map[qid], dtype=np.int64)
    retained_source = arr[0]
    anchors = arr[1 : 1 + N_DRAWS]
    if not masks["is_source"][retained_source].all() or not masks["is_target"][anchors].all():
        raise ValueError(f"Frozen anchors for {qid} failed mask verification")
else:
    source_cells = np.flatnonzero(masks["is_source"])
    eligible_all = eligible_target_anchors(xy, section_codes, target_cells, cell_type == focal_ct)
    min_pop = 2 * min_cells_per_half
    evaluable_sec_codes = [
        sc_code
        for sc_code in np.unique(section_codes[eligible_all])
        if int((section_codes[source_cells] == sc_code).sum()) >= min_pop
        and int((section_codes[target_cells] == sc_code).sum()) >= min_pop
    ]
    if not evaluable_sec_codes:
        raise ValueError(
            f"Query {qid} has no evaluable section: every section with eligible anchors must hold "
            f">= {min_pop} clean source cells and >= {min_pop} target cells of type {focal_ct!r}"
        )
    eligible = eligible_all[np.isin(section_codes[eligible_all], evaluable_sec_codes)]
    target_cells = target_cells[np.isin(section_codes[target_cells], evaluable_sec_codes)]
    if not len(eligible):
        raise ValueError(f"Query {qid} has zero eligible target anchors")
    retained_source, anchors = draw_anchors(
        source_cells, eligible, section_codes, study_id, qid, n_draws=N_DRAWS
    )

if holdout[retained_source].any():
    raise ValueError("Source cells overlap holdout!")

knn8_cap = (
    float(adata.uns["knn8_cap_um"])
    if "knn8_cap_um" in adata.uns and adata.uns["knn8_cap_um"] is not None
    else knn_distance_cap(xy, section_codes, k=8)
)

# 1. Build `train.anndata.zarr` (strictly `~holdout`)
train_rows = np.flatnonzero(~holdout)
is_source_global = np.zeros(adata.n_obs, dtype=bool)
is_source_global[retained_source] = True

train_context = context[train_rows].copy()
if collapse_non_query_contexts:
    keep_exact = (train_context == src_ctx) | (train_context == tgt_ctx)
    is_unannot_or_bg = np.isin(train_context, [UNANNOTATED_CONTEXT, AMBIGUOUS_CONTEXT, "background"])
    train_context = np.where(
        keep_exact,
        train_context,
        np.where(is_unannot_or_bg, UNANNOTATED_CONTEXT, "other_perturbed"),
    )

train_obs = pd.DataFrame(
    {
        "cell_type": cell_type[train_rows],
        "context": train_context,
        "section_id": section_names[train_rows],
        "subject_id": subject_names[train_rows],
        "is_source": is_source_global[train_rows],
        "n_counts_modeled_genes": adata.obs["n_counts_modeled_genes"].to_numpy(dtype=np.int64)[train_rows],
    },
    index=adata.obs_names.astype(str)[train_rows],
)
common_var = pd.DataFrame(
    {"feature_name": adata.var["feature_name"].astype(str).to_numpy()},
    index=adata.var_names.astype(str),
)
common_query_uns = {
    "dataset_id": query_dataset_id,
    "study_id": study_id,
    "query_id": qid,
    "query_cell_type": focal_ct,
    "source_context": src_ctx,
    "target_context": tgt_ctx,
    "normalization_id": norm_id,
    "median_total": median_total,
}

output_train = ad.AnnData(
    layers={"counts": counts[train_rows], "normalized": phi[train_rows]},
    obs=train_obs,
    var=common_var.copy(),
    obsm={"spatial": xy[train_rows]},
    uns={**common_query_uns, "knn8_cap_um": knn8_cap},
)

# 2. Build `test.anndata.zarr` (`N_DRAWS * len(retained_source)` rows, zero target expression)
src_ids = adata.obs_names.astype(str).to_numpy()[retained_source]
stacked_src_rows = np.tile(retained_source, N_DRAWS)
stacked_draws = np.repeat(np.arange(N_DRAWS, dtype=np.int64), len(retained_source))
stacked_anchor_rows = anchors.ravel()
test_obs_names = pd.Index([f"{cid}__draw{d}" for d in range(N_DRAWS) for cid in src_ids])

test_obs = pd.DataFrame(
    {
        "source_cell_id": np.tile(src_ids, N_DRAWS),
        "draw": stacked_draws,
        "section_id": section_names[stacked_src_rows],
        "cell_type": cell_type[stacked_src_rows],
        "n_counts_modeled_genes": adata.obs["n_counts_modeled_genes"].to_numpy(dtype=np.int64)[stacked_src_rows],
    },
    index=test_obs_names,
)
output_test = ad.AnnData(
    layers={"counts": counts[stacked_src_rows], "normalized": phi[stacked_src_rows]},
    obs=test_obs,
    var=common_var.copy(),
    obsm={
        "spatial": xy[stacked_anchor_rows],
        "spatial_source": xy[stacked_src_rows],
    },
    uns={**common_query_uns, "n_draws": int(N_DRAWS)},
)

# 3. Build `solution.anndata.zarr` (source + target focal cells, PCA-50, 400 um tile splits)
sol_rows = np.concatenate([retained_source, target_cells])
is_src_sol = np.zeros(len(sol_rows), dtype=bool)
is_src_sol[: len(retained_source)] = True

# The evaluation PCA must be the study-level one frozen outside every query's holdout;
# a per-query refit would silently change the energy-distance embedding between queries.
if "pca50_mean" not in adata.var or "pca50_components" not in adata.varm:
    raise ValueError(
        "Common dataset is missing the frozen evaluation PCA "
        "(var['pca50_mean'] and varm['pca50_components']); "
        "regenerate it with scripts/create_resources/prepare_and_upload_lamin.py"
    )
pca_mean = np.asarray(adata.var["pca50_mean"], dtype=np.float64)
pca_components = np.asarray(adata.varm["pca50_components"], dtype=np.float64)

split_halves, split_kinds = build_solution_splits(
    xy[sol_rows],
    section_names[sol_rows],
    all_sections,
    is_src_sol,
    study_id,
    qid,
    tile_um=split_tile_um,
    n_repeats=N_REPEATS,
    min_tiles_per_half=min_tiles_per_half,
    min_cells_per_half=min_cells_per_half,
)

sol_obs = pd.DataFrame(
    {
        "population": np.where(is_src_sol, "source", "target"),
        "section_id": section_names[sol_rows],
        "cell_type": cell_type[sol_rows],
        "context": context[sol_rows],
    },
    index=adata.obs_names.astype(str)[sol_rows],
)
sol_var = common_var.copy()
sol_var["pca50_mean"] = pca_mean

sol_uns = {
    **common_query_uns,
    # Query first, study by its short id: the full study name is in dataset_summary,
    # and a shared long prefix makes per-query labels indistinguishable when truncated.
    "dataset_name": f"{focal_ct}: {src_ctx} -> {tgt_ctx} ({study_id})",
    "dataset_summary": (
        f"Spatial context transfer of {focal_ct} from {src_ctx} to {tgt_ctx} in {adata.uns['dataset_name']}."
    ),
    "dataset_description": str(adata.uns["dataset_description"]),
    "n_draws": int(N_DRAWS),
    "n_repeats": int(N_REPEATS),
    "split_tile_um": float(split_tile_um),
    "min_tiles_per_half": int(min_tiles_per_half),
    "min_cells_per_half": int(min_cells_per_half),
    "min_reliability": float(min_reliability),
    "split_kinds_json": json.dumps(split_kinds),
}
for opt_key in ("dataset_url", "dataset_reference", "dataset_organism"):
    if opt_key in adata.uns and adata.uns[opt_key] is not None:
        val = adata.uns[opt_key]
        sol_uns[opt_key] = list(val) if isinstance(val, np.ndarray) else val

output_solution = ad.AnnData(
    layers={"counts": counts[sol_rows], "normalized": phi[sol_rows]},
    obs=sol_obs,
    var=sol_var,
    obsm={"spatial": xy[sol_rows], "split_halves": split_halves},
    varm={"pca50_components": pca_components},
    uns=sol_uns,
)

print(
    f">> Writing train ({output_train.n_obs:,}), test ({output_test.n_obs:,}), "
    f"solution ({output_solution.n_obs:,})",
    flush=True,
)
output_train.write_zarr(par["output_train"])
output_test.write_zarr(par["output_test"])
output_solution.write_zarr(par["output_solution"])
