import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool


class LigandMultimodalNetwork(nn.Module):
    """T-ALPHA-style ligand pathway adapted to current isgn batch objects."""

    def __init__(self, ligand_node_dim=18, batch_norm=True):
        super().__init__()

        self.graph_to_smiles = nn.Linear(ligand_node_dim, 768)
        self.graph_to_props = nn.Linear(ligand_node_dim, 209)

        self.ligand_sequence_projector = (
            nn.Sequential(nn.Linear(768, 512), nn.BatchNorm1d(512), nn.ReLU())
            if batch_norm
            else nn.Sequential(nn.Linear(768, 512), nn.ReLU())
        )
        self.ligand_sequence_embedding_layer = nn.Linear(1, 64)

        self.ligand_properties_embedding_layer = nn.Linear(1, 64)
        self.ligand_properties_encoder_layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=2, dim_feedforward=64, dropout=0.3, batch_first=True
        )
        self.ligand_properties_encoder = nn.TransformerEncoder(
            self.ligand_properties_encoder_layer, num_layers=1
        )

        self.ligand_sequence_decoder_layer = nn.TransformerDecoderLayer(
            d_model=64, nhead=2, dim_feedforward=64, dropout=0.3, batch_first=True
        )
        self.ligand_sequence_decoder = nn.TransformerDecoder(
            self.ligand_sequence_decoder_layer, num_layers=1
        )

        self.combined_projector = nn.Linear(209 + 512, 512)

    def _get_rdkit_vector(self, g_l):
        if hasattr(g_l, "rdkit_vector"):
            rdkit = g_l.rdkit_vector
            if rdkit.dim() == 1:
                rdkit = rdkit.unsqueeze(0)
            return rdkit.float()
        pooled = global_mean_pool(g_l.x.float(), g_l.batch)
        return self.graph_to_props(pooled)

    def _get_roberta_vector(self, g_l):
        if hasattr(g_l, "roberta_vector"):
            roberta = g_l.roberta_vector
            if roberta.dim() == 1:
                roberta = roberta.unsqueeze(0)
            return roberta.float()
        pooled = global_mean_pool(g_l.x.float(), g_l.batch)
        return self.graph_to_smiles(pooled)

    def forward(self, g_l):
        rdkit_vector = self._get_rdkit_vector(g_l)
        roberta_vector = self._get_roberta_vector(g_l)

        ligand_properties_output = self.ligand_properties_embedding_layer(
            rdkit_vector.unsqueeze(2)
        )
        ligand_properties_transformer_output = self.ligand_properties_encoder(
            ligand_properties_output
        )

        ligand_sequence_output = self.ligand_sequence_projector(roberta_vector).unsqueeze(2)
        ligand_sequence_output_embedding = self.ligand_sequence_embedding_layer(
            ligand_sequence_output
        )
        ligand_sequence_transformer_output = self.ligand_sequence_decoder(
            ligand_sequence_output_embedding,
            ligand_properties_transformer_output,
        )

        combined_ligand_output = torch.cat(
            [
                ligand_properties_transformer_output,
                ligand_sequence_transformer_output,
            ],
            dim=1,
        ).permute(0, 2, 1)

        final_ligand_transformer_output = self.combined_projector(
            combined_ligand_output
        ).permute(0, 2, 1)

        return final_ligand_transformer_output
