# The class in this file is adapted from the dMaSIF software corresponding
# to this paper: <https://www.biorxiv.org/content/10.1101/2020.12.28.424589v1.full>

import torch.nn as nn
import torch

from src.models.dmasif import dMaSIF
from src.utils.run import iterate


def _surface_debug_enabled() -> bool:
    import os

    return os.environ.get("FUSION_DEBUG_KNN", "").strip().lower() in ("1", "true", "yes", "on")


def _reindex_batch_vector(batch: torch.Tensor) -> torch.Tensor:
    if batch.numel() == 0:
        return batch
    uniq = torch.unique(batch, sorted=True)
    if uniq.numel() == 0:
        return batch
    if int(uniq[0].detach().cpu()) == 0 and int(uniq[-1].detach().cpu()) == uniq.numel() - 1:
        return batch
    mapping = torch.full(
        (int(uniq.max().detach().cpu()) + 1,),
        fill_value=-1,
        dtype=torch.long,
        device=batch.device,
    )
    mapping[uniq] = torch.arange(uniq.numel(), device=batch.device, dtype=torch.long)
    return mapping[batch]


def validate_surface_input(protein_surface_data):
    required = (
        "atom_coords",
        "atom_features",
        "atom_coords_batch",
        "surface_coords",
        "surface_normals",
        "surface_batch_idx",
    )
    missing = [key for key in required if key not in protein_surface_data or protein_surface_data[key] is None]
    if missing:
        raise RuntimeError(f"[validate_surface_input] missing fields: {missing}")

    atom_coords = protein_surface_data["atom_coords"]
    atom_features = protein_surface_data["atom_features"]
    atom_batch = protein_surface_data["atom_coords_batch"]
    surface_coords = protein_surface_data["surface_coords"]
    surface_normals = protein_surface_data["surface_normals"]
    surface_batch = protein_surface_data["surface_batch_idx"]
    pdbid_list = protein_surface_data.get("pdbid_list")

    if atom_coords.size(0) != atom_features.size(0) or atom_coords.size(0) != atom_batch.numel():
        raise RuntimeError(
            "[validate_surface_input] atom field length mismatch: "
            f"atom_coords={tuple(atom_coords.shape)} atom_features={tuple(atom_features.shape)} "
            f"atom_coords_batch={tuple(atom_batch.shape)} pdbids={pdbid_list}"
        )
    if surface_coords.size(0) != surface_normals.size(0) or surface_coords.size(0) != surface_batch.numel():
        raise RuntimeError(
            "[validate_surface_input] surface field length mismatch: "
            f"surface_coords={tuple(surface_coords.shape)} surface_normals={tuple(surface_normals.shape)} "
            f"surface_batch_idx={tuple(surface_batch.shape)} pdbids={pdbid_list}"
        )
    if atom_batch.dtype != torch.long or surface_batch.dtype != torch.long:
        raise RuntimeError(
            "[validate_surface_input] batch dtype must be torch.long: "
            f"atom_coords_batch={atom_batch.dtype} surface_batch_idx={surface_batch.dtype} pdbids={pdbid_list}"
        )
    if atom_batch.numel() and int(atom_batch.min().detach().cpu()) < 0:
        raise RuntimeError(f"[validate_surface_input] atom_coords_batch contains negative ids pdbids={pdbid_list}")
    if surface_batch.numel() and int(surface_batch.min().detach().cpu()) < 0:
        raise RuntimeError(f"[validate_surface_input] surface_batch_idx contains negative ids pdbids={pdbid_list}")
    if not torch.isfinite(atom_coords).all():
        raise RuntimeError(f"[validate_surface_input] atom_coords contains NaN/Inf pdbids={pdbid_list}")
    if not torch.isfinite(surface_coords).all():
        raise RuntimeError(f"[validate_surface_input] surface_coords contains NaN/Inf pdbids={pdbid_list}")
    if not torch.isfinite(surface_normals).all():
        raise RuntimeError(f"[validate_surface_input] surface_normals contains NaN/Inf pdbids={pdbid_list}")

    atom_batch_unique, atom_counts = torch.unique(atom_batch.detach().cpu(), sorted=True, return_counts=True)
    surface_batch_unique, surface_counts = torch.unique(surface_batch.detach().cpu(), sorted=True, return_counts=True)
    atom_ids = atom_batch_unique.tolist()
    surface_ids = surface_batch_unique.tolist()
    atom_count_map = dict(zip(atom_ids, atom_counts.tolist()))
    surface_count_map = dict(zip(surface_ids, surface_counts.tolist()))
    missing_surface_in_atom = sorted(set(surface_ids) - set(atom_ids))
    missing_atom_in_surface = sorted(set(atom_ids) - set(surface_ids))
    if missing_surface_in_atom:
        raise RuntimeError(
            "[validate_surface_input] some surface batch ids do not exist in atom batch ids: "
            f"missing={missing_surface_in_atom} atom_counts={atom_count_map} surface_counts={surface_count_map} "
            f"pdbids={pdbid_list}"
        )
    if missing_atom_in_surface:
        raise RuntimeError(
            "[validate_surface_input] some atom batch ids do not exist in surface batch ids: "
            f"missing={missing_atom_in_surface} atom_counts={atom_count_map} surface_counts={surface_count_map} "
            f"pdbids={pdbid_list}"
        )

    protein_surface_data["atom_coords_batch"] = _reindex_batch_vector(atom_batch)
    protein_surface_data["surface_batch_idx"] = _reindex_batch_vector(surface_batch)

    if _surface_debug_enabled():
        print(
            "[validate_surface_input] ok",
            f"pdbids={pdbid_list}",
            f"atom_counts={atom_count_map}",
            f"surface_counts={surface_count_map}",
            flush=True,
        )


class SurfaceConvNet(nn.Module):
    def __init__(self, device, **kwargs):
        super(SurfaceConvNet, self).__init__()

        # Set default parameters
        self.config = {
            "curvature_scales": [
                1.0,
                2.0,
                3.0,
                5.0,
                10.0,
            ],  # 5 different scales for computing 5 geometric features at each point
            "resolution": 1.0,  # The size of the voxel to ensure uniform distribution, 1.0 means there will only be 1 point for every 1ang voxel
            "distance": 1.05,  # This is the target value for the distance which sampled points will exist with respect to the set of smooth distance functions
            "variance": 0.1,  # Samples are kept with they are within this distance of the target distance
            "sup_sampling": 20,  # Number of points that are initially sampled around each atom according to a normal distribution centered at the atom's position and a std of 10ang
            "atom_feature_dim": 32,  # Dimension of the atom features extract using Graph Featurizer
            "emb_dims": 64,  # This is the final output learned embedding dimension of each surface point # CHANGE FROM 128 TO 64
            "in_channels": 42,  # Total number of geometric features + chemical features expected to feed to oritentation unit MLP
            "orientation_units": 42,  # Size of hidden layer in orientation unit MLP, kept the same as 'in_channels' in the original implementation
            "n_layers": 1,
            "radius": 9.0,  # this is the size of the convolutional surface patch being considered
            "dropout": 0.3,
            "device": device,
        }

        # Update with any additional arguments provided on initialization
        self.config.update(kwargs)

        # Initialize the protein surface encoder with the updated configuration
        self.protein_surface_encoder = dMaSIF(self.config)

    def forward(self, protein_surface_data):
        validate_surface_input(protein_surface_data)
        P = {}
        P["batch_atoms"] = protein_surface_data["atom_coords_batch"].to(
            self.config["device"]
        )
        P["atom_xyz"] = protein_surface_data["atom_coords"].to(self.config["device"])
        P["atom_features"] = protein_surface_data["atom_features"].to(
            self.config["device"]
        )
        P["xyz"] = protein_surface_data["surface_coords"].to(self.config["device"])
        P["normals"] = protein_surface_data["surface_normals"].to(self.config["device"])
        P["batch"] = protein_surface_data["surface_batch_idx"].to(self.config["device"])
        if "pdbid_list" in protein_surface_data:
            P["pdbid_list"] = protein_surface_data["pdbid_list"]
        p_sur = iterate(self.protein_surface_encoder, P)
        return p_sur
