# The functions in this file are adapted from the dMaSIF software corresponding
# to this paper: <https://www.biorxiv.org/content/10.1101/2020.12.28.424589v1.full>

from pykeops.torch import LazyTensor
import torch
import torch.nn.functional as F


def calculate_smoothed_normals(point_coords, scales=[1.0], batch=None, normals=None):
    scales = torch.Tensor(scales).type_as(point_coords)
    x_i = LazyTensor(point_coords[:, None, :])
    y_j = LazyTensor(point_coords[None, :, :])
    v_j = LazyTensor(normals[None, :, :])
    s = LazyTensor(scales[None, None, :])
    D_ij = ((x_i - y_j) ** 2).sum(-1)
    K_ij = (-D_ij / (2 * s**2)).exp()
    K_ij.ranges = diagonal_ranges(batch)
    U = K_ij.tensorprod(v_j)
    U = U.sum(dim=1)
    U = U.view(-1, len(scales), 3)
    normals = F.normalize(U, p=2, dim=-1)
    return normals


def tangent_vectors(normals):
    x, y, z = normals[..., 0], normals[..., 1], normals[..., 2]
    s = (2 * (z >= 0)) - 1.0
    a = -1 / (s + z)
    b = x * y * a
    uv = torch.stack((1 + s * x * x * a, s * b, -s * x, b, s + y * y * a, -y), dim=-1)
    uv = uv.view(uv.shape[:-1] + (2, 3))
    return uv


def curvatures(points, scales=[1.0], batch=None, normals=None, reg=0.01):
    N, S = points.shape[0], len(scales)
    ranges = diagonal_ranges(batch)
    normals_s = calculate_smoothed_normals(points, normals=normals, scales=scales, batch=batch)
    uv_s = tangent_vectors(normals_s)
    features = []

    for s, scale in enumerate(scales):
        normals = normals_s[:, s, :].contiguous()
        uv = uv_s[:, s, :, :].contiguous()
        x_i = LazyTensor(points.view(N, 1, 3))
        x_j = LazyTensor(points.view(1, N, 3))
        n_i = LazyTensor(normals.view(N, 1, 3))
        n_j = LazyTensor(normals.view(1, N, 3))
        uv_i = LazyTensor(uv.view(N, 1, 6))
        d2_ij = ((x_j - x_i) ** 2).sum(-1) * ((2 - (n_i | n_j)) ** 2)
        window_ij = (-d2_ij / (2 * (scale**2))).exp()
        P_ij = uv_i.matvecmult(x_j - x_i)
        Q_ij = uv_i.matvecmult(n_j - n_i)
        PQ_ij = P_ij.concat(Q_ij)
        PPt_PQt_ij = P_ij.tensorprod(PQ_ij)
        PPt_PQt_ij = window_ij * PPt_PQt_ij
        PPt_PQt_ij.ranges = ranges
        PPt_PQt = PPt_PQt_ij.sum(1)
        PPt_PQt = PPt_PQt.view(N, 2, 2, 2)
        PPt, PQt = PPt_PQt[:, :, 0, :], PPt_PQt[:, :, 1, :]
        PPt[:, 0, 0] += reg
        PPt[:, 1, 1] += reg
        S_op = torch.linalg.solve(PPt, PQt)
        a, b, c, d = S_op[:, 0, 0], S_op[:, 0, 1], S_op[:, 1, 0], S_op[:, 1, 1]
        mean_curvature = a + d
        gauss_curvature = a * d - b * c
        features += [mean_curvature.clamp(-1, 1), gauss_curvature.clamp(-1, 1)]

    features = torch.stack(features, dim=-1)
    return features


def diagonal_ranges(batch_x=None, batch_y=None):
    """
    Encodes block-diagonal batch structure for PyKeOps.

    NOTE: This must match the 6-uple format expected by KeOps reductions.
    We follow the original dMaSIF helper implementation:
    - ranges: [B,2] start/end indices per batch block
    - slices: [B] 1-indexed batch ids (NOT prefix sums)
    """

    def ranges_slices(batch: torch.Tensor):
        Ns = batch.bincount()
        indices = Ns.cumsum(0)
        ranges = torch.cat((0 * indices[:1], indices))
        ranges = torch.stack((ranges[:-1], ranges[1:])).t().int().contiguous().to(batch.device)
        slices = (1 + torch.arange(len(Ns), device=batch.device)).int().contiguous()
        return ranges, slices

    if batch_x is None and batch_y is None:
        return None
    if batch_y is None:
        batch_y = batch_x

    ranges_x, slices_x = ranges_slices(batch_x)
    ranges_y, slices_y = ranges_slices(batch_y)
    # IMPORTANT: KeOps expects a 6-uple with this exact ordering for block-diagonal batches.
    # Match the official T-ALPHA/dMaSIF implementation to avoid corrupted ranges in reductions.
    return ranges_x, slices_x, ranges_y, ranges_y, slices_y, ranges_x


def diagonal_ranges_from_counts(counts_x, counts_y=None):
    if counts_y is None:
        counts_y = counts_x
    slices_x = torch.cat((counts_x.new_zeros(1), counts_x)).cumsum(0).int()
    slices_y = torch.cat((counts_y.new_zeros(1), counts_y)).cumsum(0).int()
    ranges_x = torch.stack((slices_x[:-1], slices_x[1:])).t().int()
    ranges_y = torch.stack((slices_y[:-1], slices_y[1:])).t().int()
    return ranges_x, slices_x, ranges_y, slices_y, ranges_y, ranges_x

