from __future__ import annotations

"""
Original T-ALPHA protein+ligand pathways (local copy).

This module copies the *protein* and *ligand* parts of:
`/data/wbw/T-ALPHA/src/models/full_model.py::MetaModel`

It intentionally does NOT include complex graph / meta transformer / output head.
It returns the final per-branch token tensors:
- final_protein_transformer_output: (B, 512, 64)
- final_ligand_transformer_output:  (B, 512, 64)
"""

import os

import torch
from torch import nn
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import to_dense_batch

from src.models.egnn_encoder import EGNN_Encoder
from src.models.surface_convnet import SurfaceConvNet
from src.models.utils import masked_mean_pool


def _freeze_dmasif_forward() -> bool:
    """若设 FUSION_FREEZE_DMASIF=1，则 SurfaceConvNet(dMaSIF/KeOps) 前向在 no_grad 下运行，跳过其反传（缓解大点云 KeOps 反向 OOM / vector 上限）。"""
    return os.environ.get("FUSION_FREEZE_DMASIF", "").strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)).strip())
    except ValueError:
        return default


def _monitor_enabled() -> bool:
    return os.environ.get("FUSION_ENABLE_MONITOR", "").strip().lower() in ("1", "true", "yes", "y", "on")


def _stat(name: str, tensor: torch.Tensor) -> dict:
    if tensor is None:
        return {}
    with torch.no_grad():
        t = tensor.detach().float()
        flat = t.reshape(-1)
        finite = flat[torch.isfinite(flat)]
        if finite.numel() == 0:
            return {}
        out = {
            f"{name}_mean": float(finite.mean().detach().cpu()),
            f"{name}_std": float(finite.std(unbiased=False).detach().cpu()) if finite.numel() > 1 else 0.0,
            f"{name}_abs_max": float(finite.abs().max().detach().cpu()),
        }
        if t.dim() >= 2:
            norms = torch.linalg.vector_norm(t, dim=-1).reshape(-1)
            norms = norms[torch.isfinite(norms)]
            if norms.numel() > 0:
                out[f"{name}_norm_mean"] = float(norms.mean().detach().cpu())
                out[f"{name}_norm_std"] = float(norms.std(unbiased=False).detach().cpu()) if norms.numel() > 1 else 0.0
        return out


def _subsample_row_indices(batch_long: torch.Tensor, cap: int) -> torch.Tensor:
    """对 batch_long 每一类保留至多 cap 行（随机子集）。cap<=0 表示不裁剪。"""
    if cap <= 0 or batch_long.numel() == 0:
        return torch.arange(batch_long.numel(), device=batch_long.device, dtype=torch.long)
    device = batch_long.device
    keep_parts = []
    for b in torch.unique(batch_long, sorted=True):
        idx = torch.nonzero(batch_long == b, as_tuple=False).view(-1)
        if idx.numel() <= cap:
            keep_parts.append(idx)
        else:
            sel = idx[torch.randperm(idx.numel(), device=device)[:cap]]
            keep_parts.append(sel)
    return torch.cat(keep_parts, dim=0)


def _apply_dmasif_point_caps(data: dict) -> None:
    """
    在进入 SurfaceConvNet 之前按 batch 裁剪 atom / surface 点数（就地修改 data）。
    环境变量：
      DMASIF_CAP_SURFACE_POINTS — 每个 batch 内最多保留的表面点数，0=不限制
      DMASIF_CAP_ATOM_POINTS — 每个 batch 内最多保留的原子点数，0=不限制
    """
    surf_cap = _env_int("DMASIF_CAP_SURFACE_POINTS", 0)
    atom_cap = _env_int("DMASIF_CAP_ATOM_POINTS", 0)
    if surf_cap > 0 and "surface_batch_idx" in data and data["surface_coords"] is not None:
        sb = data["surface_batch_idx"]
        idx = _subsample_row_indices(sb, surf_cap)
        data["surface_coords"] = data["surface_coords"][idx]
        data["surface_normals"] = data["surface_normals"][idx]
        data["surface_batch_idx"] = data["surface_batch_idx"][idx]
    if atom_cap > 0 and "atom_coords_batch" in data and data["atom_coords"] is not None:
        ab = data["atom_coords_batch"]
        idx = _subsample_row_indices(ab, atom_cap)
        data["atom_coords"] = data["atom_coords"][idx]
        data["atom_features"] = data["atom_features"][idx]
        data["atom_coords_batch"] = data["atom_coords_batch"][idx]


class TAlphaProteinLigandPathways(nn.Module):
    def __init__(self, device="cuda", batch_norm=True):
        super().__init__()
        self.latest_monitor = {}

        self.device = device
        device_name = str(self.device).lower()
        egnn_device = "cuda" if device_name == "gpu" or device_name.startswith("cuda") else "cpu"

        # ===== PROTEIN =====
        self.protein_surface_model = SurfaceConvNet(device=device)

        self.protein_surface_encoder_layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=2, dim_feedforward=64, dropout=0.3, batch_first=True
        )
        self.protein_surface_encoder = nn.TransformerEncoder(self.protein_surface_encoder_layer, num_layers=1)

        self.protein_graph_decoder_layer = nn.TransformerDecoderLayer(
            d_model=64, nhead=2, dim_feedforward=64, dropout=0.3, batch_first=True
        )
        self.protein_graph_decoder = nn.TransformerDecoder(self.protein_graph_decoder_layer, num_layers=1)

        self.protein_sequence_decoder_layer = nn.TransformerDecoderLayer(
            d_model=64, nhead=2, dim_feedforward=64, dropout=0.3, batch_first=True
        )
        self.protein_sequence_decoder = nn.TransformerDecoder(self.protein_sequence_decoder_layer, num_layers=1)

        self.protein_graph_model = EGNN_Encoder(in_node_nf=31, n_layers=4, device=egnn_device)
        self.protein_graph_transformer_output_embedding_layer = nn.Linear(1, 512)

        self.protein_sequence_projector = (
            nn.Sequential(nn.Linear(2560, 512), nn.BatchNorm1d(512), nn.ReLU())
            if batch_norm
            else nn.Sequential(nn.Linear(2560, 512), nn.ReLU())
        )
        self.protein_sequence_embedding_layer = nn.Linear(1, 64)

        self.combined_pooled_protein_transformer_output_projector = nn.Linear(512 * 3, 512)

        # ===== LIGAND =====
        self.ligand_properties_embedding_layer = nn.Linear(1, 64)

        self.ligand_properties_encoder_layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=2, dim_feedforward=64, dropout=0.3, batch_first=True
        )
        self.ligand_properties_encoder = nn.TransformerEncoder(self.ligand_properties_encoder_layer, num_layers=1)

        self.ligand_graph_decoder_layer = nn.TransformerDecoderLayer(
            d_model=64, nhead=2, dim_feedforward=64, dropout=0.3, batch_first=True
        )
        self.ligand_graph_decoder = nn.TransformerDecoder(self.ligand_graph_decoder_layer, num_layers=1)

        self.ligand_sequence_decoder_layer = nn.TransformerDecoderLayer(
            d_model=64, nhead=2, dim_feedforward=64, dropout=0.3, batch_first=True
        )
        self.ligand_sequence_decoder = nn.TransformerDecoder(self.ligand_sequence_decoder_layer, num_layers=1)

        self.ligand_graph_model = EGNN_Encoder(in_node_nf=27, n_layers=4, device=egnn_device)
        self.ligand_graph_transformer_output_embedding_layer = nn.Linear(1, 512)

        self.ligand_sequence_projector = (
            nn.Sequential(nn.Linear(768, 512), nn.BatchNorm1d(512), nn.ReLU())
            if batch_norm
            else nn.Sequential(nn.Linear(768, 512), nn.ReLU())
        )
        self.ligand_sequence_embedding_layer = nn.Linear(1, 64)

        self.combined_pooled_ligand_transformer_output_projector = nn.Linear(209 + 512 + 512, 512)

    def forward(self, data: dict) -> tuple[torch.Tensor, torch.Tensor]:
        runtime_device = data["atom_coords"].device if isinstance(data.get("atom_coords"), torch.Tensor) else self.device
        self.device = runtime_device
        if hasattr(self.protein_surface_model, "device"):
            self.protein_surface_model.device = runtime_device
        if hasattr(self.protein_graph_model, "device"):
            self.protein_graph_model.device = runtime_device
        if hasattr(self.ligand_graph_model, "device"):
            self.ligand_graph_model.device = runtime_device

        # Move all tensor inputs to the runtime device (matches original MetaModel.forward contract).
        for key, value in list(data.items()):
            if isinstance(value, torch.Tensor):
                data[key] = value.to(runtime_device)

        # ===== PROTEIN =====
        if _freeze_dmasif_forward():
            with torch.no_grad():
                protein_surface_output = self.protein_surface_model(data)
        else:
            protein_surface_output = self.protein_surface_model(data)
        protein_surface_transformer_output = self.protein_surface_encoder(protein_surface_output)

        protein_graph_output = self.protein_graph_model(
            data["protein_graph"].node_feats,
            data["protein_graph"].node_coords,
            data["protein_graph"].edge_index,
            data["protein_graph"].edge_attr,
        )
        padded_protein_graph_output, protein_graph_mask = to_dense_batch(
            protein_graph_output, batch=data["protein_graph_batch"]
        )
        protein_graph_transformer_output = self.protein_graph_decoder(
            padded_protein_graph_output,
            protein_surface_transformer_output,
            tgt_key_padding_mask=~protein_graph_mask,
        )
        pooled_protein_graph_transformer_output = (
            masked_mean_pool(protein_graph_transformer_output, protein_graph_mask)
            .unsqueeze(1)
            .permute(0, 2, 1)
        )
        pooled_protein_graph_transformer_output = self.protein_graph_transformer_output_embedding_layer(
            pooled_protein_graph_transformer_output
        ).permute(0, 2, 1)

        protein_sequence_output = self.protein_sequence_projector(data["esm_vector"]).unsqueeze(2)
        protein_sequence_output_embedding = self.protein_sequence_embedding_layer(protein_sequence_output)
        protein_sequence_transformer_output = self.protein_sequence_decoder(
            protein_sequence_output_embedding, protein_surface_transformer_output
        )

        combined_pooled_protein_transformer_output = torch.cat(
            [
                protein_surface_transformer_output,
                protein_sequence_transformer_output,
                pooled_protein_graph_transformer_output,
            ],
            dim=1,
        ).permute(0, 2, 1)

        final_protein_transformer_output = self.combined_pooled_protein_transformer_output_projector(
            combined_pooled_protein_transformer_output
        ).permute(0, 2, 1)

        # ===== LIGAND =====
        ligand_properties_output = self.ligand_properties_embedding_layer(data["rdkit_vector"].unsqueeze(2))
        ligand_properties_transformer_output = self.ligand_properties_encoder(ligand_properties_output)

        ligand_sequence_output = self.ligand_sequence_projector(data["roberta_vector"]).unsqueeze(2)
        ligand_sequence_output_embedding = self.ligand_sequence_embedding_layer(ligand_sequence_output)
        ligand_sequence_transformer_output = self.ligand_sequence_decoder(
            ligand_sequence_output_embedding, ligand_properties_transformer_output
        )

        ligand_graph_output = self.ligand_graph_model(
            data["ligand_graph"].node_feats,
            data["ligand_graph"].node_coords,
            data["ligand_graph"].edge_index,
            data["ligand_graph"].edge_attr,
        )
        padded_ligand_graph_output, ligand_graph_mask = to_dense_batch(
            ligand_graph_output, batch=data["ligand_graph_batch"]
        )
        ligand_graph_transformer_output = self.ligand_graph_decoder(
            padded_ligand_graph_output,
            ligand_sequence_transformer_output,
            tgt_key_padding_mask=~ligand_graph_mask,
        )
        pooled_ligand_graph_transformer_output = (
            masked_mean_pool(ligand_graph_transformer_output, ligand_graph_mask)
            .unsqueeze(1)
            .permute(0, 2, 1)
        )
        pooled_ligand_graph_transformer_output = self.ligand_graph_transformer_output_embedding_layer(
            pooled_ligand_graph_transformer_output
        ).permute(0, 2, 1)

        combined_pooled_ligand_transformer_output = torch.cat(
            [
                ligand_properties_transformer_output,
                ligand_sequence_transformer_output,
                pooled_ligand_graph_transformer_output,
            ],
            dim=1,
        ).permute(0, 2, 1)

        final_ligand_transformer_output = self.combined_pooled_ligand_transformer_output_projector(
            combined_pooled_ligand_transformer_output
        ).permute(0, 2, 1)

        if _monitor_enabled():
            self.latest_monitor = {}
            self.latest_monitor.update(_stat("protein_surface_output", protein_surface_output))
            self.latest_monitor.update(_stat("protein_graph_output", protein_graph_output))
            self.latest_monitor.update(_stat("protein_seq_output", protein_sequence_output))
            self.latest_monitor.update(_stat("protein_tokens", final_protein_transformer_output))
            self.latest_monitor.update(_stat("ligand_graph_output", ligand_graph_output))
            self.latest_monitor.update(_stat("ligand_seq_output", ligand_sequence_output))
            self.latest_monitor.update(_stat("ligand_tokens", final_ligand_transformer_output))
            self.latest_monitor.update(_stat("rdkit_vector", data["rdkit_vector"]))
            self.latest_monitor.update(_stat("roberta_vector", data["roberta_vector"]))
        else:
            self.latest_monitor = {}

        return final_protein_transformer_output, final_ligand_transformer_output
