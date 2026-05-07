import os
from typing import List, Tuple

import torch
from torch_geometric.nn import knn


def _debug_enabled() -> bool:
    return os.environ.get("FUSION_DEBUG_KNN", "").strip().lower() in ("1", "true", "yes", "on")


def _cpu_unique_counts(batch: torch.Tensor) -> List[Tuple[int, int]]:
    if batch.numel() == 0:
        return []
    uniq, counts = torch.unique(batch.detach().cpu(), sorted=True, return_counts=True)
    return list(zip(uniq.tolist(), counts.tolist()))


def _tensor_meta(name: str, t: torch.Tensor) -> str:
    if t is None:
        return f"{name}=None"
    shape = tuple(t.shape)
    dtype = t.dtype
    device = t.device
    finite = True
    if t.is_floating_point():
        finite = bool(torch.isfinite(t).all().detach().cpu())
    return f"{name}: shape={shape} dtype={dtype} device={device} finite={finite}"


def _raise_knn_error(message: str, **payload) -> None:
    lines = [f"[knn_atoms] {message}"]
    for key, value in payload.items():
        lines.append(f"  - {key}: {value}")
    raise RuntimeError("\n".join(lines))


def knn_atoms(x, y, x_batch, y_batch, k):
    # x: (N, D) - reference points
    # y: (M, D) - query points
    # x_batch: (N,) - batch indices for x
    # y_batch: (M,) - batch indices for y
    if x.dim() != 2 or y.dim() != 2:
        _raise_knn_error("x/y must both be 2D", x_shape=tuple(x.shape), y_shape=tuple(y.shape))
    if x.size(0) != x_batch.numel():
        _raise_knn_error("x.size(0) != x_batch.numel()", x_shape=tuple(x.shape), x_batch_shape=tuple(x_batch.shape))
    if y.size(0) != y_batch.numel():
        _raise_knn_error("y.size(0) != y_batch.numel()", y_shape=tuple(y.shape), y_batch_shape=tuple(y_batch.shape))
    if x_batch.dtype != torch.long or y_batch.dtype != torch.long:
        _raise_knn_error("x_batch/y_batch must be torch.long", x_batch_dtype=x_batch.dtype, y_batch_dtype=y_batch.dtype)
    if x_batch.numel() and int(x_batch.min().detach().cpu()) < 0:
        _raise_knn_error("x_batch contains negative ids", x_batch_min=int(x_batch.min().detach().cpu()))
    if y_batch.numel() and int(y_batch.min().detach().cpu()) < 0:
        _raise_knn_error("y_batch contains negative ids", y_batch_min=int(y_batch.min().detach().cpu()))
    if x.numel() == 0 or y.numel() == 0:
        _raise_knn_error("empty x/y passed into knn_atoms", x_shape=tuple(x.shape), y_shape=tuple(y.shape))
    if x.is_floating_point() and not torch.isfinite(x).all():
        _raise_knn_error("x contains NaN/Inf", x_meta=_tensor_meta("x", x))
    if y.is_floating_point() and not torch.isfinite(y).all():
        _raise_knn_error("y contains NaN/Inf", y_meta=_tensor_meta("y", y))

    x_counts = _cpu_unique_counts(x_batch)
    y_counts = _cpu_unique_counts(y_batch)
    x_count_map = dict(x_counts)
    y_count_map = dict(y_counts)
    x_batch_ids = set(x_count_map)
    y_batch_ids = set(y_count_map)
    missing_in_x = sorted(y_batch_ids - x_batch_ids)
    missing_in_y = sorted(x_batch_ids - y_batch_ids)
    if missing_in_x:
        _raise_knn_error(
            "some query batch ids do not exist in reference batch ids",
            missing_in_x=missing_in_x,
            x_counts=x_counts,
            y_counts=y_counts,
        )
    if missing_in_y and _debug_enabled():
        print(f"[knn_atoms] warning: reference-only batch ids with no queries: {missing_in_y}", flush=True)

    if _debug_enabled():
        print("[knn_atoms] entering", flush=True)
        print(" ", _tensor_meta("x", x), flush=True)
        print(" ", _tensor_meta("y", y), flush=True)
        print(
            f"  x_batch: shape={tuple(x_batch.shape)} min={int(x_batch.min().detach().cpu())} "
            f"max={int(x_batch.max().detach().cpu())} unique={sorted(x_batch_ids)}",
            flush=True,
        )
        print(
            f"  y_batch: shape={tuple(y_batch.shape)} min={int(y_batch.min().detach().cpu())} "
            f"max={int(y_batch.max().detach().cpu())} unique={sorted(y_batch_ids)}",
            flush=True,
        )
        print(f"  x_counts={x_counts}", flush=True)
        print(f"  y_counts={y_counts}", flush=True)

    edge_index = knn(x, y, k=k, batch_x=x_batch, batch_y=y_batch)
    if edge_index.dim() != 2 or edge_index.size(0) != 2:
        _raise_knn_error("knn returned malformed edge_index", edge_index_shape=tuple(edge_index.shape))
    expected_edges = y.size(0) * k
    if edge_index.size(1) != expected_edges:
        _raise_knn_error(
            "knn returned unexpected number of edges",
            expected_edges=expected_edges,
            actual_edges=int(edge_index.size(1)),
            x_counts=x_counts,
            y_counts=y_counts,
            k=k,
        )

    # torch_cluster.knn(x, y, ...) returns [query_index_in_y, neighbor_index_in_x].
    query_idx = edge_index[0].view(-1, k)
    idx = edge_index[1].view(-1, k)

    if _debug_enabled():
        print(
            f"  edge_index shape={tuple(edge_index.shape)} idx_dtype={idx.dtype} "
            f"idx_min={int(idx.min().detach().cpu())} idx_max={int(idx.max().detach().cpu())}",
            flush=True,
        )

    invalid_mask = (idx < 0) | (idx >= x.size(0))
    if invalid_mask.any():
        bad_pos = torch.nonzero(invalid_mask, as_tuple=False).detach().cpu()
        bad_flat = idx[invalid_mask].detach().cpu()
        bad_query_rows = bad_pos[:, 0]
        bad_y_batches = y_batch[bad_query_rows.to(y_batch.device)].detach().cpu()
        bad_summary = []
        for loc, bad_idx, qrow, yb in zip(bad_pos.tolist(), bad_flat.tolist(), bad_query_rows.tolist(), bad_y_batches.tolist()):
            bad_summary.append(
                {
                    "idx_pos": tuple(loc),
                    "bad_idx": int(bad_idx),
                    "query_row": int(qrow),
                    "y_batch": int(yb),
                    "x_count_in_batch": int(x_count_map.get(int(yb), 0)),
                    "y_count_in_batch": int(y_count_map.get(int(yb), 0)),
                }
            )
            if len(bad_summary) >= 16:
                break
        _raise_knn_error(
            "neighbor index out of bounds before x[idx]",
            x_size0=int(x.size(0)),
            idx_min=int(idx.min().detach().cpu()),
            idx_max=int(idx.max().detach().cpu()),
            bad_examples=bad_summary,
            query_idx_shape=tuple(query_idx.shape),
            x_counts=x_counts,
            y_counts=y_counts,
        )

    dists = ((y.unsqueeze(1) - x[idx]) ** 2).sum(dim=-1)
    return idx, dists
