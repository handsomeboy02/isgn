from __future__ import annotations

"""
Cache-based binding_data for /home/wbw/isgn/models/talpha_delta_only.

This module intentionally matches the public surface of the legacy file:
- provides `Com_Dataset`
- provides `collate_fn`

But instead of reading `*_processed.pkl` + on-the-fly graph generation, it reads
per-sample cached pt files produced by:
`/home/wbw/isgn/cache_talpha_ehign_train_inputs.py`

So training can directly reuse:
- T-ALPHA protein/ligand branch inputs (no recompute)
- EHIGN DGL heterograph (no recompute)
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import dgl
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data


def _nan_policy() -> str:
    # Default strict: fail fast on NaN/Inf.
    return os.environ.get("NAN_POLICY", "raise").strip().lower() or "raise"


def _ensure_finite(name: str, t: torch.Tensor) -> torch.Tensor:
    if torch.isfinite(t).all():
        return t
    policy = _nan_policy()
    if policy == "warn_and_mean":
        x = t.clone()
        finite_mask = torch.isfinite(x)
        if finite_mask.any():
            mean_val = x[finite_mask].mean()
        else:
            mean_val = torch.tensor(0.0, dtype=x.dtype, device=x.device)
        x = torch.where(finite_mask, x, mean_val)
        return x
    if policy == "warn_and_zero":
        return torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
    raise ValueError(
        f"{name} contains NaN/Inf "
        "(set NAN_POLICY=warn_and_zero to zero-fill or NAN_POLICY=warn_and_mean to mean-fill)"
    )


def _edge_index_2xe(edge_index: Any) -> torch.Tensor:
    t = torch.as_tensor(edge_index, dtype=torch.long)
    if t.numel() == 0:
        return t.new_zeros((2, 0))
    if t.ndim != 2:
        raise ValueError(f"edge_index must be 2D, got {tuple(t.shape)}")
    if t.shape[0] == 2:
        return t.contiguous()
    if t.shape[1] == 2:
        return t.t().contiguous()
    raise ValueError(f"edge_index must be [2,E] or [E,2], got {tuple(t.shape)}")


def _ensure_2d(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 1:
        return x.unsqueeze(0)
    return x


def _to_float(x: Any) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float32)


def _to_long(x: Any) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.long)


def _ensure_atom_types(x: Any) -> torch.Tensor:
    t = _to_float(x)
    if t.ndim == 1:
        t = t.unsqueeze(-1)
    if t.ndim != 2:
        raise ValueError(f"atom_types must be 1D or 2D, got {tuple(t.shape)}")
    if t.size(-1) not in {1, 12}:
        raise ValueError(f"atom_types last dim must be 1 or 12, got {tuple(t.shape)}")
    return t


def _edge_attr_2d(edge_attr: Any, default_dim: int = 1) -> torch.Tensor:
    arr = torch.as_tensor(edge_attr, dtype=torch.float32)
    if arr.numel() == 0:
        return arr.new_zeros((0, default_dim))
    if arr.ndim == 1:
        arr = arr.view(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"edge_attr must be 1D or 2D, got {tuple(arr.shape)}")
    return arr


def _sanitize_edges(
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    num_nodes: int,
    default_edge_attr_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Ensure edge_index is within [0, num_nodes) and edge_attr matches edge count.

    This mirrors the official T-ALPHA dataset's edge sanitization to avoid CUDA
    device-side asserts when indexing h[edge_index].
    """
    edge_index = _edge_index_2xe(edge_index)
    edge_attr = _edge_attr_2d(edge_attr, default_dim=default_edge_attr_dim)

    if edge_index.numel() == 0:
        return edge_index, edge_attr[:0]

    src = edge_index[0]
    dst = edge_index[1]
    valid = (src >= 0) & (src < num_nodes) & (dst >= 0) & (dst < num_nodes)
    if valid.numel() != 0 and valid.any():
        edge_index = edge_index[:, valid]
        if edge_attr.size(0) == valid.size(0):
            edge_attr = edge_attr[valid]
        else:
            edge_attr = edge_attr[: edge_index.size(1)]
    else:
        edge_index = edge_index[:, :0]
        edge_attr = edge_attr[:0]

    # Final align: edge_attr rows must equal E
    E = edge_index.size(1)
    if edge_attr.size(0) != E:
        edge_attr = edge_attr[:E]
        if edge_attr.size(0) < E:
            pad = edge_attr.new_zeros((E - edge_attr.size(0), edge_attr.size(1)))
            edge_attr = torch.cat([edge_attr, pad], dim=0)

    return edge_index.contiguous(), edge_attr.contiguous()


def _build_ligand_data(talpha_inputs: Dict[str, Any], label: float, pdbid: str, sample_index: int) -> Data:
    x = _to_float(talpha_inputs["ligand_node_features"])
    pos = _to_float(talpha_inputs["ligand_node_coords"])
    edge_index = _edge_index_2xe(talpha_inputs["ligand_edge_idx"])
    edge_attr = _to_float(talpha_inputs["ligand_edge_attrs"])
    edge_index, edge_attr = _sanitize_edges(
        edge_index, edge_attr, num_nodes=x.size(0), default_edge_attr_dim=6
    )
    rdkit_vector = _ensure_finite("rdkit_vector", _ensure_2d(_to_float(talpha_inputs["rdkit_vector"])))
    roberta_vector = _ensure_finite("roberta_vector", _ensure_2d(_to_float(talpha_inputs["RoBERTa_vector"])))
    return Data(
        x=x,
        pos=pos,
        edge_index=edge_index,
        edge_attr=edge_attr,
        rdkit_vector=rdkit_vector,
        roberta_vector=roberta_vector,
        y=torch.tensor([float(label)], dtype=torch.float32),
        pdbid=pdbid,
        dataset_id=torch.tensor([sample_index], dtype=torch.long),
    )


def _build_protein_sequence_data(talpha_inputs: Dict[str, Any], pdbid: str, sample_index: int) -> Data:
    seq = _ensure_2d(_to_float(talpha_inputs["esm2_embedding"]))
    return Data(seq=seq, pdbid=pdbid, dataset_id=torch.tensor([sample_index], dtype=torch.long))


def _build_protein_atom_surface_data(talpha_inputs: Dict[str, Any], pdbid: str, sample_index: int) -> Data:
    atom_coords = _to_float(talpha_inputs["protein_nodes_withH_coords"])
    atom_types = _ensure_atom_types(talpha_inputs["protein_nodes_withH_atom_types"])
    atom_features = _to_float(talpha_inputs["protein_nodes_withH_features"])
    surface_coords = _to_float(talpha_inputs["protein_surface_coords"])
    surface_normals = _to_float(talpha_inputs["protein_surface_normals"])
    surface_batch_idx = _to_long(
        talpha_inputs.get(
            "protein_surface_batch_indices",
            torch.zeros((surface_coords.size(0),), dtype=torch.long),
        )
    )
    return Data(
        atom_coords=atom_coords,
        atom_types=atom_types,
        atom_features=atom_features,
        surface_coords=surface_coords,
        surface_normals=surface_normals,
        surface_batch_idx=surface_batch_idx,
        pdbid=pdbid,
        dataset_id=torch.tensor([sample_index], dtype=torch.long),
    )


def _build_placeholder_protein_graph(talpha_inputs: Dict[str, Any], pdbid: str, sample_index: int) -> Data:
    """
    This repo variant focuses on T-ALPHA branches; we do not build GVP graphs.
    Keep a lightweight protein_graph object (coords + node_feats + edges) so the
    model can choose to use it (EGNN-style) or ignore it.
    """
    x = _to_float(talpha_inputs["protein_node_coords"])
    node_feats = _to_float(talpha_inputs["protein_node_features"])
    edge_index = _edge_index_2xe(talpha_inputs["protein_edge_idx"])
    edge_attr = _to_float(talpha_inputs["protein_edge_attrs"])
    edge_index, edge_attr = _sanitize_edges(
        edge_index, edge_attr, num_nodes=node_feats.size(0), default_edge_attr_dim=6
    )
    # Provide both x and node_coords for compatibility with copied T-ALPHA code.
    return Data(
        x=x,
        node_coords=x,
        node_feats=node_feats,
        edge_index=edge_index,
        edge_attr=edge_attr,
        pdbid=pdbid,
        dataset_id=torch.tensor([sample_index], dtype=torch.long),
    )


def collate_fn(data_batch):
    data_batch = [item for item in data_batch if item is not None]
    if len(data_batch) == 0:
        return None

    ligand_list = []
    placeholder_list = []
    protein_seq_list = []
    ligand_center_list = []
    protein_atom_surface_list = []
    protein_graph_list = []
    ehign_graph_list = []
    pdbid_list = []
    dataset_id_list = []

    atom_coords_batch = []
    seq_batch = []
    surface_batch = []

    for batch_idx, sample in enumerate(data_batch):
        ligand, placeholder, pro_seq, ligand_center, protein_atom_surface, protein_graph, ehign_graph = sample
        ligand_list.append(ligand)
        placeholder_list.append(placeholder)
        protein_seq_list.append(pro_seq)
        ligand_center_list.append(ligand_center)
        protein_atom_surface_list.append(protein_atom_surface)
        protein_graph_list.append(protein_graph)
        ehign_graph_list.append(ehign_graph)
        pdbid_list.append(getattr(protein_atom_surface, "pdbid", getattr(ligand, "pdbid", f"sample_{batch_idx}")))
        dataset_id_list.append(int(getattr(protein_atom_surface, "dataset_id", torch.tensor([batch_idx])).view(-1)[0].item()))

        atom_coords_batch.append(
            torch.full((protein_atom_surface.atom_coords.size(0),), batch_idx, dtype=torch.long)
        )
        seq_batch.append(torch.full((pro_seq.seq.size(0),), batch_idx, dtype=torch.long))
        surface_batch.append(
            torch.full(
                (protein_atom_surface.surface_coords.size(0),),
                batch_idx,
                dtype=torch.long,
            )
        )

    ligand_batch = Batch.from_data_list(ligand_list)
    placeholder_batch = Batch.from_data_list(placeholder_list)
    protein_seq_batch = Batch.from_data_list(protein_seq_list)
    ligand_center_batch = torch.stack(ligand_center_list, dim=0).float()
    protein_atom_surface_batch = Batch.from_data_list(protein_atom_surface_list)
    protein_graph_batch = Batch.from_data_list(protein_graph_list)
    ehign_graph_batch = dgl.batch(ehign_graph_list)

    protein_atom_surface_batch.atom_coords_batch = torch.cat(atom_coords_batch, dim=0)
    protein_atom_surface_batch.surface_batch_idx = torch.cat(surface_batch, dim=0)
    if protein_atom_surface_batch.surface_batch_idx.numel() != protein_atom_surface_batch.surface_coords.size(0):
        raise RuntimeError("surface_batch_idx length mismatch")
    protein_seq_batch.seq_batch = torch.cat(seq_batch, dim=0)
    ligand_batch.pdbid_list = pdbid_list
    protein_seq_batch.pdbid_list = pdbid_list
    protein_atom_surface_batch.pdbid_list = pdbid_list
    protein_graph_batch.pdbid_list = pdbid_list
    ligand_batch.dataset_id_list = dataset_id_list
    protein_seq_batch.dataset_id_list = dataset_id_list
    protein_atom_surface_batch.dataset_id_list = dataset_id_list
    protein_graph_batch.dataset_id_list = dataset_id_list

    return (
        ligand_batch,
        placeholder_batch,
        protein_seq_batch,
        ligand_center_batch,
        protein_atom_surface_batch,
        protein_graph_batch,
        ehign_graph_batch,
    )


class Com_Dataset(Dataset):
    """
    Read cached per-sample pt and return (G0..G6, ehign_graph) compatible with collate_fn.
    """

    def __init__(
        self,
        data_df: pd.DataFrame,
        dis_threshold: float = 5.0,
        graph_type: str = "Graph_EHIGN",
        num_process: int = 0,
        create: bool = False,
        surf: bool = False,
        processed_data_dir: Optional[str | Path] = None,
        cache_dir: Optional[str | Path] = None,
    ):
        # Keep legacy signature compatibility:
        # old callers pass (dataset_path, data_df, dis_threshold, graph_type, num_process, create, surf)
        # In cache mode, we ignore those graph construction knobs.
        _ = (dis_threshold, graph_type, num_process, create)

        if cache_dir is None:
            # Prefer explicit env var when training scripts hardcode dataset_path as PDB root.
            env_cache = os.environ.get("TRAINCACHE_DIR", "").strip()
            if env_cache:
                cache_dir = env_cache

        self.cache_dir = Path(cache_dir)
        self.data_df = data_df
        self.protein_list = [str(x).lower() for x in data_df["pdbid"].tolist()]
        self.len = len(self.protein_list)
        self.surf = bool(surf)
        if processed_data_dir is None:
            env_processed = os.environ.get("PROCESSED_DATA_DIR", "").strip()
            processed_data_dir = env_processed or None
        self.processed_data_dir = Path(processed_data_dir) if processed_data_dir is not None else None

        if not self.cache_dir.exists():
            raise FileNotFoundError(f"cache_dir not found: {self.cache_dir}")

    def __len__(self):
        return self.len

    def __getitem__(self, index):
        pdbid = self.protein_list[index]
        pt_path = self.cache_dir / f"{pdbid}.pt"
        if not pt_path.exists():
            return None

        try:
            # PyTorch 2.6 changed default torch.load(weights_only=True), which blocks unpickling
            # custom objects like DGLGraph stored in our cache payload. We trust our own cache.
            try:
                payload = torch.load(pt_path, map_location="cpu", weights_only=False)
            except TypeError:
                payload = torch.load(pt_path, map_location="cpu")
            talpha_inputs = payload.get("talpha_inputs")
            if talpha_inputs is None:
                # Backward compatibility: older preprocessing payloads store the
                # same tensors under "talpha_record".
                talpha_inputs = payload.get("talpha_record")
            if talpha_inputs is None:
                raise KeyError("payload missing both 'talpha_inputs' and 'talpha_record'")
            label = float(payload["label"])

            ligand_data = _build_ligand_data(talpha_inputs, label=label, pdbid=pdbid, sample_index=index)
            placeholder = Data()
            protein_seq_data = _build_protein_sequence_data(talpha_inputs, pdbid=pdbid, sample_index=index)
            ligand_center = ligand_data.pos.mean(dim=0)
            protein_atom_surface_data = _build_protein_atom_surface_data(talpha_inputs, pdbid=pdbid, sample_index=index)
            protein_graph_data = _build_placeholder_protein_graph(talpha_inputs, pdbid=pdbid, sample_index=index)
        except Exception:
            if os.environ.get("FUSION_CACHE_TRACE_LOAD_ERRORS", "").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            ):
                import traceback

                print(f"[Com_Dataset] load failed pdbid={pdbid} path={pt_path}", flush=True)
                traceback.print_exc()
            return None

        if self.surf and self.processed_data_dir is not None:
            surf_path = self.processed_data_dir / f"{pdbid}_surf.pt"
            if surf_path.exists():
                surf = torch.load(surf_path, map_location="cpu")
                protein_atom_surface_data.gen_xyz = surf.get("xyz")
                protein_atom_surface_data.gen_normals = surf.get("normals")
                protein_atom_surface_data.gen_batch = surf.get("batch")

        ehign_graph = payload["ehign_graph"]
        return (
            ligand_data,
            placeholder,
            protein_seq_data,
            ligand_center,
            protein_atom_surface_data,
            protein_graph_data,
            ehign_graph,
        )


__all__ = ["Com_Dataset", "collate_fn"]
