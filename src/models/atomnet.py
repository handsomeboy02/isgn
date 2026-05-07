# The class in this file is adapted from the dMaSIF software corresponding
# to this paper: <https://www.biorxiv.org/content/10.1101/2020.12.28.424589v1.full>

import torch.nn as nn
import torch

from src.utils.knn import knn_atoms


class AtomNet_MP(nn.Module):
    def __init__(self, config):
        super(AtomNet_MP, self).__init__()
        self.args = config
        self.device = config["device"]
        self.D = config["atom_feature_dim"]
        self.k_nearest = 16
        self.n_layers = 3

        self.transform_atom_features = nn.Sequential(
            nn.Linear(self.D, self.D),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(self.D, self.D),
        ).to(self.device)

        self.atom_atom_mlp = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * self.D + 1, 2 * self.D + 1),
                    nn.LeakyReLU(negative_slope=0.2),
                    nn.Linear(2 * self.D + 1, self.D),
                )
                for _ in range(self.n_layers)
            ]
        ).to(self.device)

        self.atom_atom_norm = nn.ModuleList(
            [nn.GroupNorm(2, self.D) for _ in range(self.n_layers)]
        ).to(self.device)

        self.atom_embedding_mlp = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * self.D + 1, 2 * self.D + 1),
                    nn.LeakyReLU(negative_slope=0.2),
                    nn.Linear(2 * self.D + 1, self.D),
                )
                for _ in range(self.n_layers)
            ]
        ).to(self.device)

        self.atom_embedding_norm = nn.ModuleList(
            [nn.GroupNorm(2, self.D) for _ in range(self.n_layers)]
        ).to(self.device)

        self.relu = nn.LeakyReLU(negative_slope=0.2)

    def atom_atom_forward(self, x, y, atom_features, x_batch, y_batch):
        x = x.to(self.device)
        y = y.to(self.device)
        x_batch = x_batch.to(self.device)
        y_batch = y_batch.to(self.device)

        idx, dists = knn_atoms(x, y, x_batch, y_batch, k=self.k_nearest + 1)
        idx = idx[:, 1:]
        dists = dists[:, 1:]

        num_points = atom_features.shape[0]
        out = atom_features
        for i in range(self.n_layers):
            _, num_atomtypes = out.size()
            features = out[idx.reshape(-1), :]
            features = torch.cat([features, dists.reshape(-1, 1).to(self.device)], dim=1)
            features = features.view(num_points, self.k_nearest, num_atomtypes + 1)
            features = torch.cat([out[:, None, :].repeat(1, self.k_nearest, 1), features], dim=-1)
            messages = self.atom_atom_mlp[i](features)
            messages = messages.sum(1)
            out = out + self.relu(self.atom_atom_norm[i](messages))
        return out

    def atom_embedding_forward(self, x, y, y_atomtypes, x_batch, y_batch):
        x = x.to(self.device)
        y = y.to(self.device)
        x_batch = x_batch.to(self.device)
        y_batch = y_batch.to(self.device)

        idx, dists = knn_atoms(y, x, y_batch, x_batch, k=self.k_nearest)
        num_points = x.shape[0]
        num_dims = y_atomtypes.shape[-1]

        point_emb = torch.ones_like(x[:, 0])[:, None].repeat(1, num_dims)
        for i in range(self.n_layers):
            features = y_atomtypes[idx.reshape(-1), :]
            features = torch.cat([features, dists.reshape(-1, 1)], dim=1)
            features = features.view(num_points, self.k_nearest, num_dims + 1)
            features = torch.cat([point_emb[:, None, :].repeat(1, self.k_nearest, 1), features], dim=-1)
            messages = self.atom_embedding_mlp[i](features)
            messages = messages.sum(1)
            point_emb = point_emb + self.relu(self.atom_embedding_norm[i](messages))
        return point_emb

    def forward(self, xyz, atom_xyz, atom_features, batch, atom_batch):
        atomic_feature_embeddings = self.transform_atom_features(atom_features)
        atomic_feature_embeddings = self.atom_atom_forward(
            atom_xyz, atom_xyz, atomic_feature_embeddings, atom_batch, atom_batch
        )
        surface_embeddings = self.atom_embedding_forward(
            xyz, atom_xyz, atomic_feature_embeddings, batch, atom_batch
        )
        return surface_embeddings

