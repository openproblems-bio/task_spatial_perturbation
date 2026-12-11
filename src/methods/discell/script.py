from pathlib import Path
import random
import sys
import tempfile

import anndata as ad
import discell as dc
from discell.graph.voronoi import voronoi_edges
from discell.model.equations import spillover_mix
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch.nn import functional as F

## VIASH START
par = {
    "input_train": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/train.anndata.zarr",
    "input_test": "resources_test/task_spatial_perturbation/whole_brain_atlas_test__astrocyte__Thalamus__Isocortex/test.anndata.zarr",
    "output": "prediction.anndata.zarr",
    "epochs": 500,
    "kappa": 0.1,
    "seed": 0,
}
meta = {
    "name": "discell",
    "resources_dir": str(Path(__file__).resolve().parents[2] / "shared"),
}
## VIASH END

_here = Path(__file__).resolve()
for candidate in (meta.get("resources_dir"), str(_here.parents[2] / "shared") if len(_here.parents) > 2 else None):
    if candidate and candidate not in sys.path:
        sys.path.insert(0, candidate)

from spatial_context_utils import (  # noqa: E402
    apply_cli_overrides,
    row_normalize,
    to_phi,
)

# DisCell ae65a66 graph/kernel.py defaults: DEFAULT_MAX_EDGE_UM = 40.0, DEFAULT_TAU_UM = 20.0
MAX_EDGE_UM = 40.0
TAU_UM = 20.0
PRED_CHUNK = 4096


def voronoi_kernel(face_um: np.ndarray, dist_um: np.ndarray) -> np.ndarray:
    """DisCell's unnormalized spillover weight `face * exp(-d / tau)`."""
    return (np.asarray(face_um, dtype=np.float64) * np.exp(-np.asarray(dist_um) / TAU_UM)).astype(
        np.float32
    )


def refill_voronoi_local(
    uniq_pts: np.ndarray,
    inv: np.ndarray,
    kept_local: np.ndarray,
    sec_xy: np.ndarray,
) -> sp.csr_matrix:
    """Build `refill` clipped-Voronoi neighbor rows `(len(inv), len(sec_xy))` on `kept_local` cells."""
    n_q = len(inv)
    n_sec = len(sec_xy)
    n_kept = len(kept_local)
    if n_q == 0 or n_kept == 0:
        return sp.csr_matrix((n_q, n_sec), dtype=np.float32)

    pts = np.vstack([sec_xy[kept_local], uniq_pts])
    i, j, face, dist = voronoi_edges(pts)
    keep = dist <= MAX_EDGE_UM
    i, j, w = i[keep], j[keep], voronoi_kernel(face[keep], dist[keep])

    f1 = (i >= n_kept) & (j < n_kept)
    f2 = (j >= n_kept) & (i < n_kept)
    u_rows = np.concatenate([i[f1], j[f2]]) - n_kept
    u_cols = kept_local[np.concatenate([j[f1], i[f2]])]
    u_data = np.concatenate([w[f1], w[f2]])

    uniq_block = sp.csr_matrix(
        (u_data, (u_rows, u_cols)),
        shape=(len(uniq_pts), n_sec),
        dtype=np.float32,
    )
    out = uniq_block[inv].tocsr()
    out.sort_indices()
    return out


class SectionRelocator:
    """Per-cell relocation using one section's fitted image-free DisCell model."""

    def __init__(
        self,
        model: dc.Model,
        sec_types: np.ndarray,
        z: np.ndarray,
        w: np.ndarray,
        device: torch.device,
    ):
        self.network = model.network.to(device).eval()
        if self.network.phi_dim != 0:
            raise ValueError("DisCell Task 1 adapter supports only the image-free model")
        self.kappa = float(model.config.kappa)
        self.n_types = int(self.network.n_types)
        self.device = device
        self.sec_types = np.asarray(sec_types, dtype=np.int64)
        self.z = torch.as_tensor(np.asarray(z, dtype=np.float32), device=device)
        self.w = torch.as_tensor(np.asarray(w, dtype=np.float32), device=device)

    def responses(self, focal_types: np.ndarray, rows: sp.csr_matrix) -> torch.Tensor:
        """Expected niche response `m_psi(c, t)` of neighborhoods `rows` for `focal_types`."""
        rows = rows.tocsr()
        degree = np.diff(rows.indptr)
        neighbor_types = self.sec_types[rows.indices]
        if (neighbor_types < 0).any():
            raise ValueError("A neighbor cell type is missing from this section's DisCell model")
        t = torch.as_tensor(np.asarray(focal_types, dtype=np.int64), dtype=torch.long, device=self.device)
        owner = torch.as_tensor(np.repeat(np.arange(rows.shape[0]), degree), dtype=torch.long, device=self.device)
        h_src = F.one_hot(
            torch.as_tensor(neighbor_types, dtype=torch.long, device=self.device),
            self.n_types,
        ).float()
        gat, _ = self.network.gat(
            h_src,
            self.network.embed_t(t),
            torch.arange(len(neighbor_types), dtype=torch.long, device=self.device),
            owner,
        )
        isolated = torch.as_tensor(degree == 0, device=self.device).float()[:, None]
        context = torch.cat([gat, isolated], dim=-1)
        return self.network.prior_w(torch.cat([context, F.one_hot(t, self.n_types).float()], dim=-1))

    def influx(self, rows: sp.csr_matrix, chunk: int = 20_000) -> torch.Tensor:
        """Spillover foreign influx `rho_bar = sum_j beta_j rho_j` over row-normalized neighbors."""
        beta = row_normalize(rows.tocsr())
        cols = np.unique(beta.indices)
        out = torch.zeros((beta.shape[0], self.network.B.out_features), dtype=torch.float32, device=self.device)
        for start in range(0, len(cols), chunk):
            part = cols[start : start + chunk]
            block = beta[:, part].tocoo()
            if not block.nnz:
                continue
            weights = torch.sparse_coo_tensor(
                torch.as_tensor(np.vstack([block.row, block.col]), dtype=torch.long),
                torch.as_tensor(block.data, dtype=torch.float32),
                size=block.shape,
                check_invariants=False,
            ).to(self.device)
            rho_part = self.network.log_rho(self.z[part], self.w[part]).exp()
            out += torch.sparse.mm(weights, rho_part)
        return out

    @torch.no_grad()
    def relocate(
        self,
        src_local: np.ndarray,
        focal_types: np.ndarray,
        own_rows: sp.csr_matrix,
        targets_by_draw: dict[int, sp.csr_matrix],
    ) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        """Compute own and target relocated probability mixtures for source cells in one section."""
        n = len(src_local)
        n_genes = int(self.network.B.out_features)
        own_p = np.empty((n, n_genes), dtype=np.float32)
        moved_p = {d: np.empty((n, n_genes), dtype=np.float32) for d in targets_by_draw}

        for start in range(0, n, PRED_CHUNK):
            sl = slice(start, min(start + PRED_CHUNK, n))
            loc = src_local[sl]
            z_s, w_s = self.z[loc], self.w[loc]
            t_s = focal_types[sl]

            m_own = self.responses(t_s, own_rows[sl])
            bar_own = self.influx(own_rows[sl])
            rho_own = self.network.log_rho(z_s, w_s).exp()
            own_p[sl] = spillover_mix(rho_own, bar_own, self.kappa).exp().cpu().numpy()

            for d, tgt_rows in targets_by_draw.items():
                m_tgt = self.responses(t_s, tgt_rows[sl])
                bar_tgt = self.influx(tgt_rows[sl])
                rho_moved = self.network.log_rho(z_s, w_s + m_tgt - m_own).exp()
                moved_p[d][sl] = spillover_mix(rho_moved, bar_tgt, self.kappa).exp().cpu().numpy()

        return own_p, moved_p


par = apply_cli_overrides(par)
seed = int(par["seed"])
epochs = int(par["epochs"])
kappa = float(par["kappa"])

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")

train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])

focal_ct = str(train.uns["query_cell_type"])
median_total = float(train.uns["median_total"])

tr_xy = np.asarray(train.obsm["spatial"], dtype=np.float64)[:, :2]
tr_sec = train.obs["section_id"].astype(str).to_numpy()
tr_ct = train.obs["cell_type"].astype(str).to_numpy()
tr_of_type = tr_ct == focal_ct
tr_counts = (
    train.layers["counts"].tocsr()
    if sp.issparse(train.layers["counts"])
    else sp.csr_matrix(train.layers["counts"])
)
tr_id_to_row = pd.Series(np.arange(train.n_obs, dtype=np.int64), index=train.obs_names.astype(str))

te_src_ids = test.obs["source_cell_id"].astype(str).to_numpy()
te_src_tr_rows = tr_id_to_row.loc[te_src_ids].to_numpy(dtype=np.int64)
te_sec = test.obs["section_id"].astype(str).to_numpy()
te_draws = test.obs["draw"].to_numpy(dtype=np.int64)
te_anchor_xy = np.asarray(test.obsm["spatial"], dtype=np.float64)[:, :2]
y_src = (
    test.layers["normalized"].toarray().astype(np.float32)
    if sp.issparse(test.layers["normalized"])
    else np.asarray(test.layers["normalized"], dtype=np.float32)
)

draws_sorted = sorted(int(d) for d in np.unique(te_draws))
pred = np.empty((test.n_obs, test.n_vars), dtype=np.float32)

with tempfile.TemporaryDirectory() as tmp_dir:
    for sec_idx, sec_name in enumerate(sorted(set(te_sec))):
        sec_cells = np.flatnonzero(tr_sec == sec_name)
        if not len(sec_cells):
            raise ValueError(f"Section {sec_name!r} has test queries but zero training cells")

        sec_counts = tr_counts[sec_cells].astype(np.float32)
        if sec_counts.nnz and (
            (sec_counts.data < 0).any() or not np.array_equal(sec_counts.data, np.rint(sec_counts.data))
        ):
            raise ValueError("DisCell requires raw non-negative integer counts")

        sec_xy = np.asarray(tr_xy[sec_cells], dtype=np.float64)
        sec_labels = tr_ct[sec_cells]
        sec_adata = ad.AnnData(
            X=sec_counts,
            obs=pd.DataFrame(
                {"cell_type": pd.Categorical(sec_labels)},
                index=train.obs_names.astype(str)[sec_cells],
            ),
            var=pd.DataFrame(index=list(train.var_names.astype(str))),
            obsm={"spatial": sec_xy},
        )
        dc.build_graph(sec_adata, "cell_type", max_edge_um=MAX_EDGE_UM, tau_um=TAU_UM)
        # DisCell's default tile_cells=4096 requires >1 tile for its train/val tile split;
        # clamp on small (<12,289-cell) test sections to guarantee >=4 spatial tiles while
        # keeping exact tile_cells=4096 on every full benchmark section.
        tile_cells = min(4096, max(1, (len(sec_cells) - 1) // 3))
        config = dc.Config(
            label_key="cell_type",
            kappa=kappa,
            tile_cells=tile_cells,
            epochs=epochs,
            eval_every=min(5, epochs),
            seed=seed,
            device=str(device),
        )
        ckpt_dir = Path(tmp_dir) / f"sec_{sec_idx}"
        model = dc.fit(sec_adata, config, out_dir=ckpt_dir)

        z = np.asarray(sec_adata.obsm["X_discell_z"], dtype=np.float32)
        w = np.asarray(sec_adata.obsm["X_discell_w"], dtype=np.float32)
        lookup = {str(type_name): idx for idx, type_name in enumerate(model.type_names)}
        sec_types = np.array([lookup.get(str(lbl), -1) for lbl in sec_labels], dtype=np.int64)
        if focal_ct not in lookup:
            raise ValueError(f"Query cell type {focal_ct!r} missing from section {sec_name!r} DisCell model")
        focal_type_code = int(lookup[focal_ct])

        local_of_train = np.full(train.n_obs, -1, dtype=np.int64)
        local_of_train[sec_cells] = np.arange(len(sec_cells), dtype=np.int64)
        kept_local = np.flatnonzero(~tr_of_type[sec_cells])

        # Reference draw (draw 0) enumerates the unique source cells in this section
        d0 = draws_sorted[0]
        d0_test_rows = np.flatnonzero((te_sec == sec_name) & (te_draws == d0))
        src_tr_rows = te_src_tr_rows[d0_test_rows]
        src_local = local_of_train[src_tr_rows]
        if (src_local < 0).any():
            raise ValueError(f"Source cell outside section {sec_name!r} training indices")

        # Build refilled clipped-Voronoi own neighborhoods once for the unique source cells
        uniq_src_tr, inv_own = np.unique(src_tr_rows, return_inverse=True)
        inv_own = inv_own.ravel()
        own_rows = refill_voronoi_local(tr_xy[uniq_src_tr], inv_own, kept_local, sec_xy)
        if own_rows.nnz and tr_of_type[sec_cells[own_rows.indices]].any():
            raise ValueError("Refilled DisCell own neighborhoods contain excluded focal cells")

        # Build refilled clipped-Voronoi target anchor neighborhoods separately per draw
        draw_test_rows: dict[int, np.ndarray] = {}
        targets_by_draw: dict[int, sp.csr_matrix] = {}
        src_id_order = te_src_ids[d0_test_rows]
        pos_by_src_id = pd.Series(np.arange(len(d0_test_rows), dtype=np.int64), index=src_id_order)

        for d in draws_sorted:
            rows_d = np.flatnonzero((te_sec == sec_name) & (te_draws == d))
            # Align draw d row order with d0_test_rows by source_cell_id
            if not np.array_equal(te_src_ids[rows_d], src_id_order):
                perm = np.empty(len(rows_d), dtype=np.int64)
                perm[pos_by_src_id.loc[te_src_ids[rows_d]].to_numpy()] = rows_d
                rows_d = perm
            draw_test_rows[d] = rows_d

            q_pts = te_anchor_xy[rows_d]
            uniq_pts, inv_tgt = np.unique(q_pts, axis=0, return_inverse=True)
            inv_tgt = inv_tgt.ravel()
            tgt_rows = refill_voronoi_local(uniq_pts, inv_tgt, kept_local, sec_xy)
            if tgt_rows.nnz and tr_of_type[sec_cells[tgt_rows.indices]].any():
                raise ValueError("Refilled DisCell anchor neighborhoods contain excluded focal cells")
            targets_by_draw[d] = tgt_rows

        relocator = SectionRelocator(model, sec_types, z, w, device)
        focal_types_arr = np.full(len(src_local), focal_type_code, dtype=np.int64)
        own_p, moved_p = relocator.relocate(src_local, focal_types_arr, own_rows, targets_by_draw)

        own_phi = to_phi(own_p, median_total)
        for d, rows_d in draw_test_rows.items():
            direct_phi = to_phi(moved_p[d], median_total)
            pred[rows_d] = (y_src[rows_d] + direct_phi - own_phi).astype(np.float32)

        del relocator, model, sec_adata
        if device.type == "cuda":
            torch.cuda.empty_cache()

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
