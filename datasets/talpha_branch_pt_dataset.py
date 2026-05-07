from __future__ import annotations

"""
Thin adapter from preprocess.py PT outputs to the current T-ALPHA + EHIGN
fusion model input format.

Important schema note:
- The original repo's protein graph schema comes from gvp.data.ProteinGraphDataset,
  not from binding_data.py itself. binding_data.py only batches and forwards the
  precomputed graph object stored in processed.pkl.
- This module currently implements a compatibility baseline adapter from
  preprocessed T-ALPHA pocket features to the model's expected protein_graph
  fields.
- A future `official_schema` path should rebuild the graph exactly with the
  original ProteinGraphDataset-style construction:
    node_s = dihedrals [N, 6]
    node_v = orientations + sidechains [N, 3, 3]
    edge_s = rbf + positional embeddings [E, 32]
    edge_v = normalized edge directions [E, 1, 3]
    seq = residue identity indices [N]
"""

import ctypes
import csv
import os
import site
import sys
import types
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_PREFIX = Path(os.environ.get("CONDA_PREFIX", ""))
_CANDIDATES = []
if _PREFIX.exists():
    _CANDIDATES.extend(
        [
            _PREFIX / "lib" / "libstdc++.so.6",
            _PREFIX / "lib" / "libgcc_s.so.1",
        ]
    )
for _candidate in _CANDIDATES:
    if _candidate.exists():
        try:
            ctypes.CDLL(str(_candidate), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass
for _root in site.getsitepackages():
    _base = Path(_root) / "nvidia"
    if not _base.is_dir():
        continue
    for _lib_dir in sorted(_base.glob("*/lib")):
        if not _lib_dir.is_dir():
            continue
        for _so_path in sorted(_lib_dir.glob("*.so*")):
            if "nvblas" in _so_path.name.lower():
                continue
            try:
                ctypes.CDLL(str(_so_path), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass

import dgl
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data


def prime_runtime_libraries() -> None:
    prefix = Path(os.environ.get("CONDA_PREFIX", ""))
    candidates: List[Path] = []
    if prefix.exists():
        candidates.extend(
            [
                prefix / "lib" / "libstdc++.so.6",
                prefix / "lib" / "libgcc_s.so.1",
            ]
        )

    for candidate in candidates:
        if candidate.exists():
            try:
                ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass

    for root in site.getsitepackages():
        base = Path(root) / "nvidia"
        if not base.is_dir():
            continue
        for lib_dir in sorted(base.glob("*/lib")):
            if not lib_dir.is_dir():
                continue
            for so_path in sorted(lib_dir.glob("*.so*")):
                if "nvblas" in so_path.name.lower():
                    continue
                try:
                    ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def _torch_knn_atoms(x, y, x_batch, y_batch, k):
    x = torch.as_tensor(x, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    x_batch = torch.as_tensor(x_batch, dtype=torch.long, device=x.device)
    y_batch = torch.as_tensor(y_batch, dtype=torch.long, device=y.device)

    if x.numel() == 0 or y.numel() == 0:
        raise ValueError("knn_atoms received empty coordinates.")

    idx_rows: List[torch.Tensor] = []
    dist_rows: List[torch.Tensor] = []
    for batch_id in torch.unique(y_batch, sorted=True).tolist():
        y_mask = y_batch == batch_id
        x_mask = x_batch == batch_id
        if not torch.any(y_mask):
            continue
        if not torch.any(x_mask):
            raise ValueError(f"No reference points found for batch_id={batch_id} in knn_atoms.")

        x_local = x[x_mask]
        y_local = y[y_mask]
        global_x_idx = torch.nonzero(x_mask, as_tuple=False).view(-1)

        dists = torch.cdist(y_local, x_local, p=2).pow(2)
        k_eff = min(int(k), int(x_local.shape[0]))
        top_dists, top_idx_local = torch.topk(dists, k=k_eff, dim=1, largest=False)
        top_idx_global = global_x_idx[top_idx_local]

        if k_eff < int(k):
            pad_count = int(k) - k_eff
            pad_idx = top_idx_global[:, -1:].expand(-1, pad_count)
            pad_dists = top_dists[:, -1:].expand(-1, pad_count)
            top_idx_global = torch.cat([top_idx_global, pad_idx], dim=1)
            top_dists = torch.cat([top_dists, pad_dists], dim=1)

        idx_rows.append(top_idx_global)
        dist_rows.append(top_dists)

    return torch.cat(idx_rows, dim=0), torch.cat(dist_rows, dim=0)


def install_knn_fallback() -> None:
    knn_module = types.ModuleType("src.utils.knn")
    knn_module.knn_atoms = _torch_knn_atoms
    sys.modules["src.utils.knn"] = knn_module


def normalize_edge_index(edge_index) -> torch.Tensor:
    edge_index = torch.as_tensor(edge_index, dtype=torch.long)
    if edge_index.ndim != 2:
        raise ValueError(f"edge_index must be 2D, got shape={tuple(edge_index.shape)}")
    if edge_index.shape[0] == 2:
        return edge_index.contiguous()
    if edge_index.shape[1] == 2:
        return edge_index.t().contiguous()
    raise ValueError(f"Unsupported edge_index shape={tuple(edge_index.shape)}")


def sanitize_tensor(
    tensor: torch.Tensor,
    name: str,
    pdbid: str,
    strict: bool,
    nan_policy: str,
) -> torch.Tensor:
    if torch.isfinite(tensor).all():
        return tensor
    nonfinite_count = int((~torch.isfinite(tensor)).sum().item())
    if strict or nan_policy == "raise":
        raise RuntimeError(
            f"Non-finite values detected in {name} for pdbid={pdbid}: count={nonfinite_count}"
        )
    if nan_policy != "warn_and_zero":
        raise ValueError(f"Unsupported nan_policy={nan_policy}")
    warnings.warn(
        f"{name} for pdbid={pdbid} had {nonfinite_count} non-finite values; replacing with zeros.",
        stacklevel=2,
    )
    return torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)


def ensure_2d_float_tensor(
    x,
    name: str,
    pdbid: str,
    strict: bool,
    nan_policy: str,
) -> torch.Tensor:
    tensor = torch.as_tensor(x, dtype=torch.float32)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 2:
        raise ValueError(f"{name} for pdbid={pdbid} must be 1D or 2D, got shape={tuple(tensor.shape)}")
    return sanitize_tensor(tensor, name=name, pdbid=pdbid, strict=strict, nan_policy=nan_policy)


def ensure_atom_type_tensor(
    x,
    name: str,
    pdbid: str,
    strict: bool,
    nan_policy: str,
) -> torch.Tensor:
    tensor = torch.as_tensor(x, dtype=torch.float32)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(-1)
    if tensor.ndim != 2:
        raise ValueError(f"{name} for pdbid={pdbid} must be 1D or 2D, got shape={tuple(tensor.shape)}")
    return sanitize_tensor(tensor, name=name, pdbid=pdbid, strict=strict, nan_policy=nan_policy)


def slice_or_pad_last_dim(tensor: torch.Tensor, width: int) -> torch.Tensor:
    if tensor.shape[-1] == width:
        return tensor
    if tensor.shape[-1] > width:
        return tensor[..., :width]
    pad_width = width - tensor.shape[-1]
    pad = torch.zeros(*tensor.shape[:-1], pad_width, dtype=tensor.dtype)
    return torch.cat([tensor, pad], dim=-1)


def build_node_vectors(coords: torch.Tensor) -> torch.Tensor:
    center = coords.mean(dim=0, keepdim=True)
    vectors = coords - center
    norms = torch.linalg.norm(vectors, dim=-1, keepdim=True).clamp_min(1e-8)
    return (vectors / norms).unsqueeze(1)


def build_edge_vectors(coords: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    src = coords[edge_index[0]]
    dst = coords[edge_index[1]]
    vectors = dst - src
    norms = torch.linalg.norm(vectors, dim=-1, keepdim=True).clamp_min(1e-8)
    return (vectors / norms).unsqueeze(1)


def build_graph_seq(protein_node_features: torch.Tensor) -> torch.Tensor:
    # Compatibility baseline:
    # the original graph schema used residue sequence integers from
    # gvp.data.ProteinGraphDataset(seq in [0, 19] per residue). The
    # preprocessed T-ALPHA PT payload does not contain that residue-level
    # sequence for the pocket graph, so we derive a placeholder categorical
    # signal from the first 20 channels when available.
    if protein_node_features.size(-1) >= 20:
        return protein_node_features[:, :20].argmax(dim=-1).long()
    return torch.zeros((protein_node_features.size(0),), dtype=torch.long)


def map_talpha_payload(
    payload: Dict[str, Any],
    *,
    allow_raw_for_debug: bool,
) -> Tuple[Dict[str, Any], str]:
    if "talpha_record" in payload:
        talpha = dict(payload["talpha_record"])
        if "RoBERTa_vector" in talpha and "roberta_vector" not in talpha:
            talpha["roberta_vector"] = talpha["RoBERTa_vector"]
        talpha["is_scaled"] = True
        talpha["protein_graph_schema"] = "compatibility_baseline"
        return talpha, "apply"

    if "talpha_raw_record" in payload:
        if not allow_raw_for_debug:
            raise RuntimeError("Raw preprocessed PT detected. Formal training requires apply/consistent features.")
        warnings.warn("WARNING: using raw unscaled features for debug only.", stacklevel=2)
        raw = payload["talpha_raw_record"]
        talpha = {
            "protein_node_features": raw["pocket_feats_raw"],
            "protein_node_coords": raw["pocket_coords"],
            "protein_edge_idx": raw["pocket_edges"],
            "protein_edge_attrs": raw["pocket_edge_attrs_raw"],
            "ligand_node_features": raw["ligand_feats_raw"],
            "ligand_node_coords": raw["ligand_coords"],
            "ligand_edge_idx": raw["ligand_edges"],
            "ligand_edge_attrs": raw["ligand_edge_attrs_raw"],
            "protein_nodes_withH_coords": raw["protein_nodes_withH_coords"],
            "protein_nodes_withH_atom_types": raw["protein_nodes_withH_atom_types"],
            "protein_nodes_withH_features": raw["prot_feats_raw"],
            "protein_surface_coords": raw["protein_surface_coords"],
            "protein_surface_normals": raw["protein_surface_normals"],
            "rdkit_vector": raw["rdkit_vec_raw"],
            "roberta_vector": raw["transformer_vec_raw"],
            "esm2_embedding": raw["esm2_emb_raw"],
            "is_scaled": False,
            "protein_graph_schema": "compatibility_baseline",
        }
        return talpha, "raw"

    raise KeyError("Payload contains neither 'talpha_record' nor 'talpha_raw_record'.")


def build_model_inputs_from_talpha(
    talpha: Dict[str, Any],
    ehign_graph,
    label,
    *,
    pdbid: str,
    strict: bool,
    nan_policy: str,
):
    """
    Build the model-facing inputs from preprocessed PT payload fields.

    Protein graph note:
    - Official/original schema source in this repo is
      gvp.data.ProteinGraphDataset, which constructs:
        node_s: dihedrals, shape [N, 6]
        node_v: orientations + sidechains, shape [N, 3, 3]
        edge_s: rbf + positional embeddings, shape [E, 32]
        edge_v: normalized edge direction, shape [E, 1, 3]
        seq: residue identity indices in [0, 19], shape [N]
    - The preprocessed T-ALPHA PT files do not currently carry that original
      GVP graph payload. They carry T-ALPHA pocket node/edge features plus
      coordinates. Therefore the graph built below is a compatibility
      baseline adapter rather than the original official schema.
    - Future `official_schema` work should reuse the original
      ProteinGraphDataset-style construction end-to-end instead of deriving
      fields from T-ALPHA pocket features.
    """
    ligand_node_features = ensure_2d_float_tensor(
        talpha["ligand_node_features"], "ligand_node_features", pdbid, strict, nan_policy
    )
    ligand_edge_index = normalize_edge_index(talpha["ligand_edge_idx"])
    ligand_edge_attrs = ensure_2d_float_tensor(
        talpha["ligand_edge_attrs"], "ligand_edge_attrs", pdbid, strict, nan_policy
    )
    ligand_coords = ensure_2d_float_tensor(
        talpha["ligand_node_coords"], "ligand_node_coords", pdbid, strict, nan_policy
    )
    rdkit_vector = ensure_2d_float_tensor(
        talpha["rdkit_vector"], "rdkit_vector", pdbid, strict, nan_policy
    )
    roberta_vector = ensure_2d_float_tensor(
        talpha["roberta_vector"], "roberta_vector", pdbid, strict, nan_policy
    )

    ligand_data = Data(
        x=ligand_node_features.float(),
        edge_index=ligand_edge_index.long(),
        edge_attr=ligand_edge_attrs.float(),
        pos=ligand_coords.float(),
        rdkit_vector=rdkit_vector.float(),
        roberta_vector=roberta_vector.float(),
        y=torch.tensor([float(label)], dtype=torch.float32),
    )

    seq = ensure_2d_float_tensor(talpha["esm2_embedding"], "esm2_embedding", pdbid, strict, nan_policy)
    if seq.shape[-1] not in {1024, 2560}:
        raise ValueError(f"esm2_embedding for pdbid={pdbid} must end with 1024 or 2560, got {seq.shape[-1]}")
    protein_sequence_data = Data(seq=seq.float())

    atom_coords = ensure_2d_float_tensor(
        talpha["protein_nodes_withH_coords"], "protein_nodes_withH_coords", pdbid, strict, nan_policy
    )
    atom_types = ensure_atom_type_tensor(
        talpha["protein_nodes_withH_atom_types"], "protein_nodes_withH_atom_types", pdbid, strict, nan_policy
    )
    atom_features_core = ensure_2d_float_tensor(
        talpha["protein_nodes_withH_features"], "protein_nodes_withH_features", pdbid, strict, nan_policy
    )
    atom_features = torch.cat([atom_types.float(), atom_features_core.float()], dim=-1)
    if atom_features.shape[-1] not in {22, 32}:
        raise ValueError(
            f"protein atom feature width for pdbid={pdbid} must be 22 or 32 after assembly, got {atom_features.shape[-1]}"
        )
    surface_coords = ensure_2d_float_tensor(
        talpha["protein_surface_coords"], "protein_surface_coords", pdbid, strict, nan_policy
    )
    surface_normals = ensure_2d_float_tensor(
        talpha["protein_surface_normals"], "protein_surface_normals", pdbid, strict, nan_policy
    )
    protein_atom_surface_data = Data(
        atom_coords=atom_coords.float(),
        atom_features=atom_features.float(),
        atom_types=atom_types.float(),
        surface_coords=surface_coords.float(),
        surface_normals=surface_normals.float(),
    )

    protein_node_features = ensure_2d_float_tensor(
        talpha["protein_node_features"], "protein_node_features", pdbid, strict, nan_policy
    )
    protein_node_coords = ensure_2d_float_tensor(
        talpha["protein_node_coords"], "protein_node_coords", pdbid, strict, nan_policy
    )
    protein_edge_index = normalize_edge_index(talpha["protein_edge_idx"])
    protein_edge_attrs = ensure_2d_float_tensor(
        talpha["protein_edge_attrs"], "protein_edge_attrs", pdbid, strict, nan_policy
    )

    # Compatibility baseline for the current T-ALPHA + EHIGN model variant:
    # - node_s is adapted from T-ALPHA pocket node features, not original GVP dihedrals.
    # - node_v is a single normalized coordinate-to-center vector [N, 1, 3], not
    #   the original [N, 3, 3] orientation/sidechain tuple.
    # - seq is inferred from the first 20 node feature channels when available,
    #   not the original residue sequence integer tensor.
    # - edge_s is adapted from T-ALPHA pocket edge attributes, not original
    #   rbf + positional embeddings.
    # - edge_v is a normalized edge direction [E, 1, 3], which matches the
    #   geometric intent of the original schema but not its full feature stack.
    node_s = slice_or_pad_last_dim(protein_node_features.float(), 8)
    node_v = build_node_vectors(protein_node_coords.float())
    seq_ids = build_graph_seq(protein_node_features.float())
    edge_s = slice_or_pad_last_dim(protein_edge_attrs.float(), 3)
    edge_v = build_edge_vectors(protein_node_coords.float(), protein_edge_index.long())
    protein_graph_data = Data(
        x=protein_node_coords.float(),
        edge_index=protein_edge_index.long(),
        node_s=node_s.float(),
        node_v=node_v.float(),
        seq=seq_ids.long(),
        edge_s=edge_s.float(),
        edge_v=edge_v.float(),
        graph_schema=talpha.get("protein_graph_schema", "compatibility_baseline"),
    )
    return ligand_data, protein_sequence_data, protein_atom_surface_data, protein_graph_data, ehign_graph


def build_model_inputs_from_official_cache(
    official_model_inputs: Dict[str, Any],
    ehign_graph,
    label,
    *,
    pdbid: str,
    strict: bool,
    nan_policy: str,
    protein_graph_scope: str,
):
    """
    Build model inputs exclusively from payload["official_model_inputs"].
    This path MUST NOT derive "official" protein graph fields from T-ALPHA pocket features.
    """
    if not isinstance(official_model_inputs, dict):
        raise TypeError(f"official_model_inputs for pdbid={pdbid} must be a dict.")
    schema_version = official_model_inputs.get("schema_version", None)
    if not schema_version:
        raise KeyError(f"official_model_inputs.schema_version missing for pdbid={pdbid}")

    ligand = official_model_inputs.get("ligand_graph")
    if not isinstance(ligand, dict):
        raise KeyError(f"official_model_inputs.ligand_graph missing for pdbid={pdbid}")
    ligand_x = ensure_2d_float_tensor(ligand["x"], "official.ligand_graph.x", pdbid, strict, nan_policy)
    ligand_edge_index = normalize_edge_index(ligand["edge_index"])
    ligand_edge_attr = ensure_2d_float_tensor(
        ligand["edge_attr"], "official.ligand_graph.edge_attr", pdbid, strict, nan_policy
    )
    ligand_pos = ensure_2d_float_tensor(ligand["pos"], "official.ligand_graph.pos", pdbid, strict, nan_policy)
    if ligand_pos.shape[-1] != 3:
        raise ValueError(f"official.ligand_graph.pos for pdbid={pdbid} must end with 3, got {ligand_pos.shape[-1]}")
    rdkit_vector = ensure_2d_float_tensor(
        ligand["rdkit_vector"], "official.ligand_graph.rdkit_vector", pdbid, strict, nan_policy
    )
    roberta_vector = ensure_2d_float_tensor(
        ligand["roberta_vector"], "official.ligand_graph.roberta_vector", pdbid, strict, nan_policy
    )
    if rdkit_vector.shape[-1] != 209:
        raise ValueError(f"official rdkit_vector for pdbid={pdbid} must end with 209, got {rdkit_vector.shape[-1]}")
    if roberta_vector.shape[-1] != 768:
        raise ValueError(
            f"official roberta_vector for pdbid={pdbid} must end with 768, got {roberta_vector.shape[-1]}"
        )

    ligand_data = Data(
        x=ligand_x.float(),
        edge_index=ligand_edge_index.long(),
        edge_attr=ligand_edge_attr.float(),
        pos=ligand_pos.float(),
        rdkit_vector=rdkit_vector.float(),
        roberta_vector=roberta_vector.float(),
        y=torch.tensor([float(label)], dtype=torch.float32),
        graph_schema=ligand.get("schema", "talpha_ligand_graph"),
        is_scaled=bool(ligand.get("is_scaled", False)),
    )

    protein_seq = official_model_inputs.get("protein_sequence")
    if not isinstance(protein_seq, dict):
        raise KeyError(f"official_model_inputs.protein_sequence missing for pdbid={pdbid}")
    seq = ensure_2d_float_tensor(protein_seq["seq"], "official.protein_sequence.seq", pdbid, strict, nan_policy)
    if seq.shape[-1] not in {1024, 2560}:
        raise ValueError(f"official protein_sequence.seq for pdbid={pdbid} must end with 1024 or 2560, got {seq.shape[-1]}")
    protein_sequence_data = Data(seq=seq.float(), schema=protein_seq.get("schema", "talpha_esm2_embedding"))

    atom_surface = official_model_inputs.get("protein_atom_surface")
    if not isinstance(atom_surface, dict):
        raise KeyError(f"official_model_inputs.protein_atom_surface missing for pdbid={pdbid}")
    atom_coords = ensure_2d_float_tensor(atom_surface["atom_coords"], "official.atom_surface.atom_coords", pdbid, strict, nan_policy)
    atom_types = ensure_atom_type_tensor(atom_surface["atom_types"], "official.atom_surface.atom_types", pdbid, strict, nan_policy)
    atom_features = ensure_2d_float_tensor(atom_surface["atom_features"], "official.atom_surface.atom_features", pdbid, strict, nan_policy)
    surface_coords = ensure_2d_float_tensor(
        atom_surface["surface_coords"], "official.atom_surface.surface_coords", pdbid, strict, nan_policy
    )
    surface_normals = ensure_2d_float_tensor(
        atom_surface["surface_normals"], "official.atom_surface.surface_normals", pdbid, strict, nan_policy
    )
    if atom_coords.shape[-1] != 3 or surface_coords.shape[-1] != 3 or surface_normals.shape[-1] != 3:
        raise ValueError(f"official atom/surface coords/normals must end with 3 for pdbid={pdbid}")
    if atom_types.shape != (atom_coords.shape[0], 1):
        raise ValueError(f"official atom_types must be [N,1] aligned with atom_coords for pdbid={pdbid}")
    if atom_features.shape[0] != atom_coords.shape[0]:
        raise ValueError(f"official atom_features first dim must align with atom_coords for pdbid={pdbid}")
    if surface_normals.shape != surface_coords.shape:
        raise ValueError(f"official surface_normals must match surface_coords shape for pdbid={pdbid}")
    protein_atom_surface_data = Data(
        atom_coords=atom_coords.float(),
        atom_features=atom_features.float(),
        atom_types=atom_types.float(),
        surface_coords=surface_coords.float(),
        surface_normals=surface_normals.float(),
        schema=atom_surface.get("schema", "talpha_atom_surface"),
    )

    if protein_graph_scope == "full_protein":
        pg = official_model_inputs.get("protein_graph_full")
    elif protein_graph_scope == "talpha_pocket":
        pg = official_model_inputs.get("protein_graph_talpha_pocket")
    else:
        raise ValueError(f"Unsupported protein_graph_scope={protein_graph_scope}")
    if not isinstance(pg, dict):
        raise KeyError(f"official protein graph cache missing for pdbid={pdbid}, scope={protein_graph_scope}")
    x = ensure_2d_float_tensor(pg["x"], "official.protein_graph.x", pdbid, strict, nan_policy)
    if x.shape[-1] != 3:
        raise ValueError(f"official protein_graph.x for pdbid={pdbid} must be [N,3], got {tuple(x.shape)}")
    seq_ids = torch.as_tensor(pg["seq"], dtype=torch.long)
    if seq_ids.ndim != 1 or seq_ids.shape[0] != x.shape[0]:
        raise ValueError(f"official protein_graph.seq for pdbid={pdbid} must be [N], align with x, got {tuple(seq_ids.shape)}")
    node_s = ensure_2d_float_tensor(pg["node_s"], "official.protein_graph.node_s", pdbid, strict, nan_policy)
    if tuple(node_s.shape) != (x.shape[0], 6):
        raise ValueError(f"official protein_graph.node_s for pdbid={pdbid} must be [N,6], got {tuple(node_s.shape)}")
    node_v = torch.as_tensor(pg["node_v"], dtype=torch.float32)
    if node_v.ndim != 3 or tuple(node_v.shape[1:]) != (3, 3) or node_v.shape[0] != x.shape[0]:
        raise ValueError(f"official protein_graph.node_v for pdbid={pdbid} must be [N,3,3], got {tuple(node_v.shape)}")
    node_v = sanitize_tensor(node_v, name="official.protein_graph.node_v", pdbid=pdbid, strict=strict, nan_policy=nan_policy)
    edge_index = normalize_edge_index(pg["edge_index"])
    if edge_index.shape[0] != 2:
        raise ValueError(f"official protein_graph.edge_index for pdbid={pdbid} must be [2,E], got {tuple(edge_index.shape)}")
    edge_s = ensure_2d_float_tensor(pg["edge_s"], "official.protein_graph.edge_s", pdbid, strict, nan_policy)
    if edge_s.shape[1] != 32 or edge_s.shape[0] != edge_index.shape[1]:
        raise ValueError(f"official protein_graph.edge_s for pdbid={pdbid} must be [E,32], got {tuple(edge_s.shape)}")
    edge_v = torch.as_tensor(pg["edge_v"], dtype=torch.float32)
    if edge_v.ndim != 3 or tuple(edge_v.shape[1:]) != (1, 3) or edge_v.shape[0] != edge_index.shape[1]:
        raise ValueError(f"official protein_graph.edge_v for pdbid={pdbid} must be [E,1,3], got {tuple(edge_v.shape)}")
    edge_v = sanitize_tensor(edge_v, name="official.protein_graph.edge_v", pdbid=pdbid, strict=strict, nan_policy=nan_policy)
    mask = None
    if "mask" in pg:
        mask = torch.as_tensor(pg["mask"], dtype=torch.bool)
        if mask.ndim != 1 or mask.shape[0] != x.shape[0]:
            raise ValueError(f"official protein_graph.mask for pdbid={pdbid} must be [N], got {tuple(mask.shape)}")

    protein_graph_data = Data(
        x=x.float(),
        edge_index=edge_index.long(),
        node_s=node_s.float(),
        node_v=node_v.float(),
        seq=seq_ids.long(),
        edge_s=edge_s.float(),
        edge_v=edge_v.float(),
        mask=mask,
        graph_schema=pg.get("schema", "official_gvp_protein_graph"),
        graph_scope=pg.get("scope", protein_graph_scope),
        schema_version=schema_version,
    )
    return ligand_data, protein_sequence_data, protein_atom_surface_data, protein_graph_data, ehign_graph


def _load_manifest_pdbids(manifest_path: Path) -> List[str]:
    suffix = manifest_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(manifest_path)
    elif suffix in {".tsv", ".txt"}:
        df = pd.read_csv(manifest_path, sep="\t")
    else:
        raise ValueError(f"Unsupported manifest format: {manifest_path}")
    if "pdbid" not in df.columns:
        raise KeyError(f"Manifest missing required 'pdbid' column: {manifest_path}")
    return [str(item) for item in df["pdbid"].tolist()]


class TAlphaBranchPTDataset(Dataset):
    def __init__(
        self,
        pt_dir: str | Path,
        manifest: Optional[str | Path] = None,
        mode: str = "apply",
        strict: bool = True,
        nan_policy: str = "raise",
        allow_raw_for_debug: bool = False,
        use_official_model_inputs: bool = True,
        protein_graph_scope: str = "talpha_pocket",
        protein_graph_adapter_mode: str = "official_cache",
        pt_files: Optional[List[str]] = None,
    ):
        self.pt_dir = Path(pt_dir)
        self.mode = mode
        self.strict = strict
        self.nan_policy = nan_policy
        self.allow_raw_for_debug = allow_raw_for_debug
        self.use_official_model_inputs = bool(use_official_model_inputs)
        self.protein_graph_scope = str(protein_graph_scope)
        self.protein_graph_adapter_mode = str(protein_graph_adapter_mode)

        if not self.pt_dir.exists():
            raise FileNotFoundError(f"PT directory not found: {self.pt_dir}")
        if self.nan_policy not in {"raise", "warn_and_zero"}:
            raise ValueError(f"Unsupported nan_policy={self.nan_policy}")
        if self.mode not in {"apply", "raw", "auto"}:
            raise ValueError(f"Unsupported mode={self.mode}")
        if self.protein_graph_adapter_mode not in {"official_cache", "compatibility_baseline", "disabled"}:
            raise ValueError(f"Unsupported protein_graph_adapter_mode={self.protein_graph_adapter_mode}")
        if self.protein_graph_scope not in {"full_protein", "talpha_pocket"}:
            raise ValueError(f"Unsupported protein_graph_scope={self.protein_graph_scope}")

        if pt_files is not None:
            self.pt_paths = [self.pt_dir / file_name for file_name in pt_files]
        elif manifest is not None:
            pdbids = _load_manifest_pdbids(Path(manifest))
            self.pt_paths = [self.pt_dir / f"{pdbid}.pt" for pdbid in pdbids]
        else:
            self.pt_paths = sorted(self.pt_dir.glob("*.pt"))

        missing = [str(path) for path in self.pt_paths if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing PT files: {missing[:5]}")

    def __len__(self) -> int:
        return len(self.pt_paths)

    def __getitem__(self, index: int):
        pt_path = self.pt_paths[index]
        payload = torch.load(pt_path, map_location="cpu")
        official_inputs = payload.get("official_model_inputs")
        talpha = None
        if "talpha_record" in payload:
            source_mode = "apply"
        elif "talpha_raw_record" in payload:
            source_mode = "raw"
        else:
            raise KeyError("Payload contains neither 'talpha_record' nor 'talpha_raw_record'.")

        if not self.use_official_model_inputs or self.protein_graph_adapter_mode != "official_cache":
            talpha, source_mode = map_talpha_payload(payload, allow_raw_for_debug=self.allow_raw_for_debug)

        if self.mode == "apply" and source_mode != "apply":
            raise RuntimeError(f"Expected apply PT for {pt_path.name}, found source_mode={source_mode}")
        if self.mode == "raw" and source_mode != "raw":
            raise RuntimeError(f"Expected raw PT for {pt_path.name}, found source_mode={source_mode}")

        return {
            "pdbid": str(payload["pdbid"]),
            "label": torch.tensor(float(payload["label"]), dtype=torch.float32),
            "source_mode": source_mode,
            "ehign_graph": payload["ehign_graph"],
            "ehign_meta": payload.get("ehign_meta", {}),
            "talpha": talpha,
            "official_model_inputs": official_inputs,
            "strict": self.strict,
            "nan_policy": self.nan_policy,
            "protein_graph_scope": self.protein_graph_scope,
            "protein_graph_adapter_mode": self.protein_graph_adapter_mode,
        }


@dataclass
class TAlphaBranchPTBatch:
    inputs: Tuple[Any, ...]
    label: torch.Tensor
    pdbid: List[str]
    ehign_meta: List[Dict[str, Any]]
    source_mode: List[str]

    def __getitem__(self, index: int):
        return self.inputs[index]

    def __len__(self) -> int:
        return len(self.inputs)

    def __iter__(self):
        return iter(self.inputs)


def talpha_branch_pt_collate_fn(samples: Sequence[Dict[str, Any]]) -> Optional[TAlphaBranchPTBatch]:
    samples = [sample for sample in samples if sample is not None]
    if not samples:
        return None

    ligand_list = []
    protein_seq_list = []
    protein_atom_surface_list = []
    protein_graph_list = []
    ehign_graph_list = []
    pdbids: List[str] = []
    labels: List[float] = []
    ehign_meta: List[Dict[str, Any]] = []
    source_mode: List[str] = []

    for sample in samples:
        adapter_mode = sample.get("protein_graph_adapter_mode", "official_cache")
        if adapter_mode == "official_cache":
            official_inputs = sample.get("official_model_inputs")
            if official_inputs is None:
                raise RuntimeError(
                    f"official_cache adapter requested but payload lacks official_model_inputs for pdbid={sample['pdbid']}"
                )
            ligand_data, protein_seq_data, protein_atom_surface_data, protein_graph_data, ehign_graph = (
                build_model_inputs_from_official_cache(
                    official_inputs,
                    sample["ehign_graph"],
                    sample["label"].item(),
                    pdbid=sample["pdbid"],
                    strict=sample["strict"],
                    nan_policy=sample["nan_policy"],
                    protein_graph_scope=sample.get("protein_graph_scope", "talpha_pocket"),
                )
            )
        elif adapter_mode == "compatibility_baseline":
            warnings.warn(
                "Using compatibility_baseline adapter; not official GVP schema.",
                stacklevel=2,
            )
            ligand_data, protein_seq_data, protein_atom_surface_data, protein_graph_data, ehign_graph = (
                build_model_inputs_from_talpha(
                    sample["talpha"],
                    sample["ehign_graph"],
                    sample["label"].item(),
                    pdbid=sample["pdbid"],
                    strict=sample["strict"],
                    nan_policy=sample["nan_policy"],
                )
            )
        elif adapter_mode == "disabled":
            raise RuntimeError("protein_graph_adapter_mode=disabled is not supported for this model path.")
        else:
            raise ValueError(f"Unsupported protein_graph_adapter_mode={adapter_mode}")
        ligand_list.append(ligand_data)
        protein_seq_list.append(protein_seq_data)
        protein_atom_surface_list.append(protein_atom_surface_data)
        protein_graph_list.append(protein_graph_data)
        ehign_graph_list.append(ehign_graph)
        pdbids.append(sample["pdbid"])
        labels.append(float(sample["label"].item()))
        ehign_meta.append(sample["ehign_meta"])
        source_mode.append(sample["source_mode"])

    ligand_batch = Batch.from_data_list(ligand_list)
    protein_seq_batch = Batch.from_data_list(protein_seq_list)
    protein_atom_surface_batch = Batch.from_data_list(protein_atom_surface_list)
    protein_graph_batch = Batch.from_data_list(protein_graph_list)
    ehign_graph_batch = dgl.batch(ehign_graph_list)

    seq_batch_parts = []
    atom_batch_parts = []
    surface_batch_parts = []
    ligand_center_parts = []
    for batch_idx, (ligand_data, protein_seq_data, protein_atom_surface_data) in enumerate(
        zip(ligand_list, protein_seq_list, protein_atom_surface_list)
    ):
        seq_batch_parts.append(torch.full((protein_seq_data.seq.size(0),), batch_idx, dtype=torch.long))
        atom_batch_parts.append(
            torch.full((protein_atom_surface_data.atom_coords.size(0),), batch_idx, dtype=torch.long)
        )
        surface_batch_parts.append(
            torch.full((protein_atom_surface_data.surface_coords.size(0),), batch_idx, dtype=torch.long)
        )
        ligand_center_parts.append(ligand_data.pos.mean(dim=0))

    protein_seq_batch.seq_batch = torch.cat(seq_batch_parts, dim=0)
    protein_atom_surface_batch.atom_coords_batch = torch.cat(atom_batch_parts, dim=0)
    protein_atom_surface_batch.surface_batch_idx = torch.cat(surface_batch_parts, dim=0)
    ligand_center = torch.stack(ligand_center_parts, dim=0).float()
    labels_tensor = torch.tensor(labels, dtype=torch.float32)

    inputs = (
        ligand_batch,
        None,
        protein_seq_batch,
        ligand_center,
        protein_atom_surface_batch,
        protein_graph_batch,
        ehign_graph_batch,
    )
    return TAlphaBranchPTBatch(
        inputs=inputs,
        label=labels_tensor,
        pdbid=pdbids,
        ehign_meta=ehign_meta,
        source_mode=source_mode,
    )


def recursive_to_device(value: Any, device: torch.device):
    if value is None:
        return None
    if isinstance(value, TAlphaBranchPTBatch):
        return TAlphaBranchPTBatch(
            inputs=tuple(recursive_to_device(item, device) for item in value.inputs),
            label=recursive_to_device(value.label, device),
            pdbid=value.pdbid,
            ehign_meta=value.ehign_meta,
            source_mode=value.source_mode,
        )
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dgl.DGLGraph):
        return value.to(device)
    if hasattr(value, "to") and value.__class__.__module__.startswith("torch_geometric"):
        return value.to(device)
    if isinstance(value, dict):
        return {key: recursive_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [recursive_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(recursive_to_device(item, device) for item in value)
    return value


def assert_finite(value: Any, path: str = "root") -> None:
    if value is None:
        return
    if isinstance(value, TAlphaBranchPTBatch):
        assert_finite(value.inputs, path=f"{path}.inputs")
        assert_finite(value.label, path=f"{path}.label")
        return
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise RuntimeError(f"Non-finite tensor detected at {path}")
        return
    if isinstance(value, dgl.DGLGraph):
        for ntype in value.ntypes:
            for key, tensor in value.nodes[ntype].data.items():
                assert_finite(tensor, path=f"{path}.nodes[{ntype}].{key}")
        for etype in value.canonical_etypes:
            for key, tensor in value.edges[etype].data.items():
                assert_finite(tensor, path=f"{path}.edges[{etype}].{key}")
        return
    if hasattr(value, "to_dict") and value.__class__.__module__.startswith("torch_geometric"):
        for key, tensor in value.to_dict().items():
            assert_finite(tensor, path=f"{path}.{key}")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            assert_finite(item, path=f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            assert_finite(item, path=f"{path}[{idx}]")
        return
