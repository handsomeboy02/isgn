"""T-ALPHA-style protein branch with adapters for current isgn inputs."""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch


TALPHA_ROOT = os.environ.get(
    "TALPHA_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../T-ALPHA"))
)
if TALPHA_ROOT not in sys.path:
    sys.path.append(TALPHA_ROOT)

from src.models.egnn_encoder import EGNN_Encoder
from src.models.surface_convnet import SurfaceConvNet as TAlphaSurfaceConvNet


def _masked_mean_pool(x, mask):
    mask = mask.unsqueeze(-1).to(dtype=x.dtype)
    total = (x * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return total / denom


class ProteinMultimodalNetwork(nn.Module):
    def __init__(self, config, device):
        super().__init__()

        self.config = config
        self.device = device
        self.target_surface_tokens = 512

        self.protein_surface_model = TAlphaSurfaceConvNet(device=device)

        self.protein_surface_encoder_layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=2, dim_feedforward=64, dropout=0.3, batch_first=True
        )
        self.protein_surface_encoder = nn.TransformerEncoder(
            self.protein_surface_encoder_layer, num_layers=1
        )

        self.protein_graph_model = EGNN_Encoder(
            in_node_nf=31, n_layers=4, in_edge_nf=6, device=device
        )
        self.protein_graph_decoder_layer = nn.TransformerDecoderLayer(
            d_model=64, nhead=2, dim_feedforward=64, dropout=0.3, batch_first=True
        )
        self.protein_graph_decoder = nn.TransformerDecoder(
            self.protein_graph_decoder_layer, num_layers=1
        )
        self.protein_graph_transformer_output_embedding_layer = nn.Linear(1, 512)

        self.protein_sequence_adapter = nn.Linear(1024, 2560)
        self.protein_sequence_projector = nn.Sequential(
            nn.Linear(2560, 512), nn.BatchNorm1d(512), nn.ReLU()
        )
        self.protein_sequence_embedding_layer = nn.Linear(1, 64)
        self.protein_sequence_decoder_layer = nn.TransformerDecoderLayer(
            d_model=64, nhead=2, dim_feedforward=64, dropout=0.3, batch_first=True
        )
        self.protein_sequence_decoder = nn.TransformerDecoder(
            self.protein_sequence_decoder_layer, num_layers=1
        )

        self.atom_feature_adapter = nn.Linear(22, 32)
        self.graph_node_adapter = nn.Linear(35, 31)
        self.graph_edge_adapter = nn.Linear(35, 6)

        self.combined_pooled_protein_transformer_output_projector = nn.Linear(
            512 * 3, 512
        )
        self.final_protein_projection = nn.Linear(64, 512)

    def _build_surface_input(self, protein):
        atom_coords = protein.atom_coords.float()

        atom_coords_batch = getattr(protein, "atom_coords_batch", None)
        if atom_coords_batch is None:
            atom_coords_batch = torch.zeros(
                (atom_coords.size(0),), dtype=torch.long, device=atom_coords.device
            )

        atom_features = getattr(protein, "atom_features", None)
        if atom_features is None:
            atom_features = getattr(protein, "atom_types")
        atom_features = atom_features.float()
        if atom_features.size(-1) == 22:
            atom_features = self.atom_feature_adapter(atom_features)
        elif atom_features.size(-1) != 32:
            raise ValueError(
                f"Unsupported atom feature width {atom_features.size(-1)}; expected 22 or 32."
            )

        surface_coords = getattr(protein, "gen_xyz", None)
        if surface_coords is None:
            surface_coords = getattr(protein, "surface_coords", None)
        # fallback: create a minimal zero surface if completely missing
        if surface_coords is None:
            surface_coords = atom_coords.new_zeros((1, 3))

        surface_normals = getattr(protein, "gen_normals", None)
        if surface_normals is None:
            surface_normals = getattr(protein, "surface_normals", None)
        if surface_normals is None:
            surface_normals = atom_coords.new_zeros((surface_coords.size(0), 3))

        surface_batch_idx = getattr(protein, "gen_batch", None)
        if surface_batch_idx is None:
            surface_batch_idx = getattr(protein, "surface_batch_idx", None)
        if surface_batch_idx is None:
            surface_batch_idx = atom_coords.new_zeros((surface_coords.size(0),), dtype=torch.long)

        return {
            "atom_coords_batch": atom_coords_batch,
            "atom_coords": atom_coords,
            "atom_features": atom_features,
            "surface_coords": surface_coords.float(),
            "surface_normals": surface_normals.float(),
            "surface_batch_idx": surface_batch_idx,
        }

    def _build_graph_inputs(self, protein_graph):
        """
        Support two protein_graph schemas:
        1) Legacy GVP-like schema (node_s/node_v/seq/edge_s/edge_v) used in older adapters.
        2) T-ALPHA original schema (node_feats/edge_attr + coords/edge_index) as used by
           /data/wbw/T-ALPHA/src/models/full_model.py with EGNN_Encoder(in_node_nf=31, in_edge_nf=6).
        """
        if hasattr(protein_graph, "node_feats") and hasattr(protein_graph, "edge_attr"):
            node_feats = protein_graph.node_feats.float()
            edge_attr = protein_graph.edge_attr.float()
            if node_feats.size(-1) != 31:
                raise ValueError(
                    f"Unsupported protein_graph.node_feats width {node_feats.size(-1)}; expected 31 (T-ALPHA schema)."
                )
            if edge_attr.size(-1) != 6:
                raise ValueError(
                    f"Unsupported protein_graph.edge_attr width {edge_attr.size(-1)}; expected 6 (T-ALPHA schema)."
                )
            return node_feats, edge_attr

        # Fallback: legacy GVP-like schema
        node_s = protein_graph.node_s.float()
        node_v = protein_graph.node_v.float().reshape(protein_graph.node_v.size(0), -1)
        seq = protein_graph.seq.long().clamp(min=0, max=19)
        seq_onehot = F.one_hot(seq, num_classes=20).float()

        node_raw = torch.cat([node_s, node_v, seq_onehot], dim=-1)
        if node_raw.size(-1) == 31:
            node_feats = node_raw
        elif node_raw.size(-1) == 35:
            node_feats = self.graph_node_adapter(node_raw)
        else:
            raise ValueError(
                f"Unsupported protein graph node width {node_raw.size(-1)}; expected 31 or 35."
            )

        edge_s = protein_graph.edge_s.float()
        edge_v = protein_graph.edge_v.float().reshape(protein_graph.edge_v.size(0), -1)
        edge_raw = torch.cat([edge_s, edge_v], dim=-1)
        if edge_raw.size(-1) == 6:
            edge_attr = edge_raw
        elif edge_raw.size(-1) == 35:
            edge_attr = self.graph_edge_adapter(edge_raw)
        else:
            raise ValueError(
                f"Unsupported protein graph edge width {edge_raw.size(-1)}; expected 6 or 35."
            )

        return node_feats, edge_attr

    def _pool_sequence_embeddings(self, pro_seq):
        seq_tensor = pro_seq.seq.float()
        seq_batch = getattr(pro_seq, "seq_batch", None)
        if seq_batch is None:
            seq_batch = getattr(pro_seq, "batch", None)
        if seq_batch is None:
            seq_batch = torch.zeros(
                (seq_tensor.size(0),), dtype=torch.long, device=seq_tensor.device
            )

        dense_seq, seq_mask = to_dense_batch(seq_tensor, seq_batch)
        return _masked_mean_pool(dense_seq, seq_mask)

    def _match_surface_tokens(self, surface_output):
        if surface_output.size(1) == self.target_surface_tokens:
            return surface_output
        resized = F.adaptive_avg_pool1d(
            surface_output.transpose(1, 2), self.target_surface_tokens
        )
        return resized.transpose(1, 2)

    def forward(self, pro_seq, protein, protein_graph, ligand_center, return_aux=False, return_tokens=False):
        del ligand_center

        pro_seq = pro_seq.to(self.device)
        protein = protein.to(self.device)
        protein_graph = protein_graph.to(self.device)

        protein_surface_input = self._build_surface_input(protein)
        protein_surface_output = self.protein_surface_model(protein_surface_input)
        protein_surface_transformer_output = self.protein_surface_encoder(
            protein_surface_output
        )

        protein_graph_node_feats, protein_graph_edge_attr = self._build_graph_inputs(
            protein_graph
        )
        protein_graph_output = self.protein_graph_model(
            protein_graph_node_feats,
            protein_graph.x.float(),
            protein_graph.edge_index,
            protein_graph_edge_attr,
        )
        padded_protein_graph_output, protein_graph_mask = to_dense_batch(
            protein_graph_output, batch=protein_graph.batch
        )
        protein_graph_transformer_output = self.protein_graph_decoder(
            padded_protein_graph_output,
            protein_surface_transformer_output,
            tgt_key_padding_mask=~protein_graph_mask,
        )
        pooled_protein_graph_transformer_output = _masked_mean_pool(
            protein_graph_transformer_output, protein_graph_mask
        ).unsqueeze(1).permute(0, 2, 1)
        pooled_protein_graph_transformer_output = (
            self.protein_graph_transformer_output_embedding_layer(
                pooled_protein_graph_transformer_output
            ).permute(0, 2, 1)
        )

        pooled_sequence_output = self._pool_sequence_embeddings(pro_seq)
        if pooled_sequence_output.size(-1) == 1024:
            pooled_sequence_output = self.protein_sequence_adapter(pooled_sequence_output)
        elif pooled_sequence_output.size(-1) != 2560:
            raise ValueError(
                f"Unsupported sequence width {pooled_sequence_output.size(-1)}; expected 1024 or 2560."
            )

        protein_sequence_output = self.protein_sequence_projector(
            pooled_sequence_output
        ).unsqueeze(2)
        protein_sequence_output_embedding = self.protein_sequence_embedding_layer(
            protein_sequence_output
        )
        protein_sequence_transformer_output = self.protein_sequence_decoder(
            protein_sequence_output_embedding, protein_surface_transformer_output
        )

        protein_surface_transformer_output = self._match_surface_tokens(
            protein_surface_transformer_output
        )
        combined_pooled_protein_transformer_output = torch.cat(
            [
                protein_surface_transformer_output,
                protein_sequence_transformer_output,
                pooled_protein_graph_transformer_output,
            ],
            dim=1,
        ).permute(0, 2, 1)
        final_protein_transformer_output = (
            self.combined_pooled_protein_transformer_output_projector(
                combined_pooled_protein_transformer_output
            ).permute(0, 2, 1)
        )

        protein_embedding = self.final_protein_projection(
            final_protein_transformer_output.mean(dim=1)
        )
        protein_surface_summary = protein_surface_transformer_output.mean(dim=1)

        if return_aux and return_tokens:
            return protein_embedding, protein_surface_summary, final_protein_transformer_output
        if return_aux:
            return protein_embedding, protein_surface_summary
        return protein_embedding
