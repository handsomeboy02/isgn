import os
import atexit


def _apply_default_train_env() -> None:
    """
    训练所需环境变量默认值（仅当外部未 export 时写入）。
    新预处理 cache：random_train / random_valid；测试集缺省时复用 valid cache。
    dMaSIF：默认 FUSION_FREEZE_DMASIF=0（开启 SurfaceConvNet/KeOps 反向传播）。
    """
    defaults = {
        # --- cache（与 preprocess 产物一致时可改路径）---
        "TRAINCACHE_DIR": "/mnt/nas/wbw/talpha_ehign_preprocess/pt/random_train_cache",
        "VALIDCACHE_DIR": "/mnt/nas/wbw/talpha_ehign_preprocess/pt/random_valid_cache",
        "TESTCACHE_DIR": "/mnt/nas/wbw/talpha_ehign_preprocess/pt/consistent_features_casf2016/consistent_features_casf2016",
        # --- CSV ---
        "FUSION_TRAIN_CSV": "/mnt/nas/wbw/talpha_ehign_preprocess/cluster_split/random_train.csv",
        "FUSION_VALID_CSV": "/mnt/nas/wbw/talpha_ehign_preprocess/cluster_split/random_valid.csv",
        "FUSION_TEST_CSV": "/mnt/nas/wbw/talpha_ehign_preprocess/cluster_split/test.csv",
        # --- dMaSIF / KeOps：禁止默认冻结前向（冻结则无反传）---
        "FUSION_FREEZE_DMASIF": "0",    
        # --- AMP：与训练循环一致；若 KeOps 反传报错可设 FUSION_DISABLE_TRAIN_AUTOCAST=1 ---
        "FUSION_DISABLE_AMP_FORWARD": "0",
        "FUSION_DISABLE_TRAIN_AUTOCAST": "0",
        "FUSION_ENABLE_MONITOR": "0",
        # 注意：不设 FUSION_OUTPUT_DIR，由下方用 FUSION_RUN_NAME 生成 .fusion/runs/<name>/
    }
    for key, val in defaults.items():
        if not os.environ.get(key, "").strip():
            os.environ[key] = val
    # dMaSIF / KeOps 定位：export FUSION_DEBUG_DMASIF=1 → 小 batch、单进程 DataLoader（未单独设时才覆盖）
    if os.environ.get("FUSION_DEBUG_DMASIF", "").strip().lower() in ("1", "true", "yes", "on"):
        if not os.environ.get("FUSION_BATCH_SIZE", "").strip():
            os.environ["FUSION_BATCH_SIZE"] = "2"
        if not os.environ.get("FUSION_NUM_WORKERS", "").strip():
            os.environ["FUSION_NUM_WORKERS"] = "0"
        if not os.environ.get("FUSION_DMASIF_BACKWARD_PROBE", "").strip():
            os.environ["FUSION_DMASIF_BACKWARD_PROBE"] = "0"
    # 同步诊断：需要同步 CUDA 错误栈时 export FUSION_CUDA_LAUNCH_BLOCKING=1（须在 import torch 前）
    if os.environ.get("FUSION_CUDA_LAUNCH_BLOCKING", "").strip().lower() in ("1", "true", "yes", "on"):
        os.environ["CUDA_LAUNCH_BLOCKING"] = "1"


_apply_default_train_env()

import sys
import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.distributed as dist
import warnings
from datetime import datetime
from sklearn import metrics

# from test_fusion import test_2019, test_2013, test_bdb
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import torch.nn.functional as F
# from torch_geometric.data import DataLoader
from torch.utils.data import DataLoader # # from torch_geometric dataloader to torch dataloader
from torch.utils.data.distributed import DistributedSampler
from sklearn.linear_model import LinearRegression
from easydict import EasyDict
import scipy
import yaml
from models.talpha_delta_only.model import DTIPredictor  # pyright: ignore[reportMissingImports]
# from binding_data import PLBA_Dataset, Com_Dataset
from binding_data import Com_Dataset, collate_fn
import pandas as pd
from pathlib import Path


def _report_pt_cache_alignment(cache_dir: str, data_df: pd.DataFrame, name: str, scan_cap: int = 8000) -> None:
    """Compare CSV pdbid column to <cache_dir>/<pdbid>.pt so misaligned TRAINCACHE_DIR fails fast."""
    cdir = Path(cache_dir)
    ids = [str(x).lower() for x in data_df["pdbid"].tolist()]
    n_pt_dir = len(list(cdir.glob("*.pt")))
    cap = min(len(ids), scan_cap)
    hits = sum(1 for pid in ids[:cap] if (cdir / f"{pid}.pt").is_file())
    misses = [pid for pid in ids[:cap] if not (cdir / f"{pid}.pt").is_file()][:12]
    print(
        f"CACHE_ALIGN {name}: {n_pt_dir} *.pt under {cache_dir}; "
        f"first {cap} CSV pdbids → {hits} matched, {cap - hits} missing",
        flush=True,
    )
    if misses:
        print(
            f"CACHE_ALIGN {name} missing file examples (need lowercase name): "
            + ", ".join(f"{m}.pt" for m in misses),
            flush=True,
        )


import wandb
import random
import numpy as np
from torch.cuda.amp import autocast, GradScaler

def seed_everything(seed: int, deterministic: bool = False) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        try:
            torch.use_deterministic_algorithms(False)
        except Exception:
            pass


def seed_worker(worker_id):
    base_seed = int(os.environ.get("FUSION_SEED", "100"))
    rank = get_rank()
    worker_seed = (base_seed + rank * 10000 + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)

device = torch.device('cuda')
_DIST_STATE = {
    "use_ddp": False,
    "rank": 0,
    "local_rank": 0,
    "world_size": 1,
}


def setup_distributed():
    use_ddp_env = env_bool("FUSION_USE_DDP", False)
    has_torchrun_env = all(k in os.environ for k in ("LOCAL_RANK", "RANK", "WORLD_SIZE"))
    use_ddp = use_ddp_env or has_torchrun_env
    if use_ddp_env and not has_torchrun_env:
        raise RuntimeError(
            "FUSION_USE_DDP=1 requires torchrun so LOCAL_RANK/RANK/WORLD_SIZE are set. "
            "Use: CUDA_VISIBLE_DEVICES=2,3 FUSION_USE_DDP=1 "
            "torchrun --standalone --nproc_per_node=2 train_talpha_delta_only.py"
        )
    if not use_ddp:
        return False, 0, 0, 1, torch.device("cuda")

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    dev = torch.device("cuda", local_rank)
    _DIST_STATE.update(
        {
            "use_ddp": True,
            "rank": rank,
            "local_rank": local_rank,
            "world_size": world_size,
        }
    )
    return True, rank, local_rank, world_size, dev


def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


atexit.register(cleanup_distributed)


def is_dist():
    return dist.is_available() and dist.is_initialized()


def get_rank():
    if is_dist():
        return dist.get_rank()
    return _DIST_STATE["rank"]


def get_world_size():
    if is_dist():
        return dist.get_world_size()
    return _DIST_STATE["world_size"]


def is_main_process():
    return get_rank() == 0


def main_print(*args, **kwargs):
    if is_main_process():
        print(*args, **kwargs)


def main_wandb_log(payload):
    if is_main_process():
        wandb.log(payload)


class _TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            try:
                stream.write(data)
                stream.flush()
            except (ValueError, OSError):
                pass

    def flush(self):
        for stream in self.streams:
            try:
                stream.flush()
            except (ValueError, OSError):
                pass


def setup_run_logging(output_dir, run_name):
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, f"{run_name}.log")
    log_file = open(log_path, "a", buffering=1, encoding="utf-8")
    sys.stdout = _TeeStream(sys.stdout, log_file)
    sys.stderr = _TeeStream(sys.stderr, log_file)
    print(f"📝 Logging to: {log_path}")
    return log_file


def env_int(name, default):
    value = os.environ.get(name, '').strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        print(f"⚠️ Invalid {name}={value!r}, falling back to {default}")
        return default

def env_bool(name, default=False):
    value = os.environ.get(name, '').strip().lower()
    if not value:
        return default
    if value in {'1', 'true', 'yes', 'y', 'on'}:
        return True
    if value in {'0', 'false', 'no', 'n', 'off'}:
        return False
    print(f"⚠️ Invalid {name}={value!r}, falling back to {default}")
    return default


def env_float(name, default):
    value = os.environ.get(name, '').strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        print(f"⚠️ Invalid {name}={value!r}, falling back to {default}")
        return default


def _amp_forward_enabled() -> bool:
    """FUSION_DISABLE_AMP_FORWARD / FUSION_DISABLE_TRAIN_AUTOCAST=1 时整网前向不用 autocast（含 dMaSIF/KeOps）。"""
    if env_bool("FUSION_DISABLE_AMP_FORWARD", False):
        return False
    if env_bool("FUSION_DISABLE_TRAIN_AUTOCAST", False):
        return False
    return True


def run_dmaisf_backward_probe(model, data_batch, device, w_phys: float = 0.5) -> None:
    """
    用与 my_train 相同的前向 + AMP + GradScaler.backward（不 optimizer.step），
    区分 OOM / KeOps-CUDA / 数值问题；并打印表面点、原子数与 surface_batch_idx 分布。
    关闭：FUSION_DMASIF_BACKWARD_PROBE=0
    """
    if not env_bool("FUSION_DMASIF_BACKWARD_PROBE", True):
        return
    print(
        "DMASIF_BACKWARD_PROBE: starting forward+backward (first-run KeOps compile / large atoms may take minutes)...",
        flush=True,
    )
    data = set_gpu(data_batch, device)
    prot = data[4]
    n_surf = int(prot.surface_coords.shape[0])
    n_atoms = int(prot.atom_coords.shape[0])
    sbi = prot.surface_batch_idx
    if sbi is not None and sbi.numel():
        bs = int(sbi.max().item()) + 1
        bc = torch.bincount(sbi, minlength=bs)
        per_graph = bc.cpu().tolist()
    else:
        bs, per_graph = 0, []
    print(
        "DMASIF_BACKWARD_PROBE batch_graphs=", bs,
        "surface_pts=", n_surf,
        "atoms=", n_atoms,
        "amp_forward=", _amp_forward_enabled(),
        "FUSION_FREEZE_DMASIF=", os.environ.get("FUSION_FREEZE_DMASIF", ""),
    )
    print("DMASIF_BACKWARD_PROBE surface_pts_per_graph:", per_graph)
    acb = getattr(prot, "atom_coords_batch", None)
    if acb is not None and acb.numel():
        bs2 = int(acb.max().item()) + 1
        print("DMASIF_BACKWARD_PROBE atoms_per_graph:", torch.bincount(acb, minlength=bs2).cpu().tolist())

    use_amp = _amp_forward_enabled()
    # NOTE: This probe does not optimizer.step(); calling GradScaler.update() would assert
    # ("No inf checks were recorded prior to update.") on newer torch versions.
    scaler = GradScaler(enabled=use_amp)
    pred_lp = pred_pl = aff = loss = None
    try:

        def _forward_loss():
            nonlocal pred_lp, pred_pl, aff, loss
            pred_lp, pred_pl, aff = model(data)
            loss_aff = F.mse_loss(aff, data[0].y)
            loss_lp = F.mse_loss(pred_lp, data[0].y)
            loss_pl = F.mse_loss(pred_pl, data[0].y)
            loss_consist = F.mse_loss(pred_lp, pred_pl)
            loss = loss_aff + w_phys * (loss_lp + loss_pl + loss_consist)

        if _amp_forward_enabled():
            with autocast():
                _forward_loss()
        else:
            _forward_loss()

        if not torch.isfinite(loss):
            print("DMASIF_BACKWARD_PROBE WARN: loss non-finite", float(loss.detach().cpu()))
        if use_amp:
            scaler.scale(loss).backward()
            # No scaler.update() here: update() expects inf checks recorded by scaler.step/unscale_.
        else:
            loss.backward()
        print("DMASIF_BACKWARD_PROBE OK loss=", float(loss.detach().cpu()))
    except (RuntimeError, ValueError, MemoryError) as e:
        msg_l = str(e).lower()
        print("DMASIF_BACKWARD_PROBE FAIL:", type(e).__name__, e)
        if "out of memory" in msg_l:
            print(
                "DMASIF_BACKWARD_PROBE_HINT: GPU OOM → 减小 FUSION_BATCH_SIZE，"
                "或 DMASIF_CAP_ATOM_POINTS（勿把表面裁到 <512，会破坏下游维度）"
            )
        elif "max_size" in msg_l or "bad_alloc" in msg_l:
            print(
                "DMASIF_BACKWARD_PROBE_HINT: PyKeOps backward 内部分配失败（常见于 Genred backward / nvrtc）。"
                "forward 已通过：问题在 KeOps 反传。训练路径默认按图拆分 dMaSIF（DMASIF_ITERATE_PER_GRAPH=1）；"
                "若仍失败可试：升级 pykeops；FUSION_FREEZE_DMASIF=1；减小 DMASIF_CAP_ATOM_POINTS；batch>=2。"
            )
        elif "batch" in msg_l and "norm" in msg_l:
            print("DMASIF_BACKWARD_PROBE_HINT: BatchNorm 需要 batch>=2（训练模式），勿单独用 FUSION_BATCH_SIZE=1")
        elif "cuda" in msg_l or "keops" in msg_l or "launch" in msg_l:
            print(
                "DMASIF_BACKWARD_PROBE_HINT: CUDA/KeOps → "
                "export FUSION_CUDA_LAUNCH_BLOCKING=1（须在 import torch 前），"
                "或 FUSION_DISABLE_TRAIN_AUTOCAST=1"
            )
        elif "nan" in msg_l or "inf" in msg_l:
            print("DMASIF_BACKWARD_PROBE_HINT: 非有限值 → 检查 cache 标定与 NAN_POLICY")
        elif "mat1" in msg_l and "mat2" in msg_l:
            print(
                "DMASIF_BACKWARD_PROBE_HINT: 线性层维度不匹配 → 勿将 DMASIF_CAP_SURFACE_POINTS 设为 <512（cache 表面为 512 点）"
            )
        raise
    finally:
        model.zero_grad(set_to_none=True)
        del data


def get_model_monitor(model):
    """兼容普通模块和 DataParallel，返回最近一次 forward 的监控字典。"""
    src_model = model.module if hasattr(model, 'module') else model
    monitor = getattr(src_model, 'latest_monitor', None)
    if isinstance(monitor, dict):
        return monitor
    return {}


def get_fusion_modules(model):
    """返回当前 fusion 路径中需要单独优化的模块。"""
    src_model = model.module if hasattr(model, 'module') else model
    modules = []
    if hasattr(src_model, 'gate_fusion'):
        modules.append(src_model.gate_fusion)
    if hasattr(src_model, 'tri_gate_fusion'):
        modules.append(src_model.tri_gate_fusion)
    if hasattr(src_model, 'fusion_layer'):
        modules.append(src_model.fusion_layer)
    if hasattr(src_model, 'esm_correction_layer'):
        modules.append(src_model.esm_correction_layer)
    if not modules:
        raise AttributeError(
            f"Unsupported model layout: {type(src_model).__name__} exposes neither fusion_layer nor esm_correction_layer."
        )
    return modules


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model

"""
NOTE: This training entrypoint uses the cache-based dataset and collate_fn from `binding_data`.
The legacy in-script collate_fn (processed.pkl / old surface pipeline) has been removed.
"""

def set_gpu(data, device):
    data_gpu = []
    for g in data:
        data_gpu.append(g.to(device, non_blocking=True))
    return data_gpu


def _batch_debug_identity(data):
    try:
        prot = data[4]
    except Exception:
        return {"pdbid_list": None, "dataset_id_list": None}
    pdbids = getattr(prot, "pdbid_list", None)
    dataset_id_list = getattr(prot, "dataset_id_list", None)
    return {
        "pdbid_list": list(pdbids) if pdbids is not None else None,
        "dataset_id_list": list(dataset_id_list) if dataset_id_list is not None else None,
    }


def _save_bad_batch(filepath, data, exc):
    identity = _batch_debug_identity(data)
    bad_path = os.path.join(filepath, "bad_batches.txt")
    with open(bad_path, "a", encoding="utf-8") as f:
        f.write(
            f"error={type(exc).__name__}: {exc}\n"
            f"pdbid_list={identity['pdbid_list']}\n"
            f"dataset_id_list={identity['dataset_id_list']}\n\n"
        )


def _extract_val_ids(data, n_items: int):
    """Best-effort extract per-sample ids from collated batch for DDP val de-dup."""
    pdbids = getattr(data[0], "pdbid_list", None)
    if pdbids is None:
        pdbids = getattr(data[4], "pdbid_list", None)
    if pdbids is None:
        pdbids = [None] * n_items
    else:
        pdbids = list(pdbids)
        if len(pdbids) < n_items:
            pdbids = pdbids + [None] * (n_items - len(pdbids))
        elif len(pdbids) > n_items:
            pdbids = pdbids[:n_items]

    dataset_ids = getattr(data[0], "dataset_id_list", None)
    if dataset_ids is None:
        dataset_ids = getattr(data[4], "dataset_id_list", None)
    if dataset_ids is None:
        dataset_ids = [None] * n_items
    else:
        dataset_ids = list(dataset_ids)
        if len(dataset_ids) < n_items:
            dataset_ids = dataset_ids + [None] * (n_items - len(dataset_ids))
        elif len(dataset_ids) > n_items:
            dataset_ids = dataset_ids[:n_items]
    return dataset_ids, pdbids


def metrics_reg(targets,predicts):
    targets = np.asarray(targets, dtype=np.float64).reshape(-1)
    predicts = np.asarray(predicts, dtype=np.float64).reshape(-1)
    finite_mask = np.isfinite(targets) & np.isfinite(predicts)
    if not finite_mask.all():
        n_bad = int((~finite_mask).sum())
        print(f"⚠️ metrics_reg: dropped {n_bad} non-finite pairs before metric computation.", flush=True)
    targets = targets[finite_mask]
    predicts = predicts[finite_mask]
    if targets.size < 2:
        raise ValueError(f"metrics_reg requires >=2 finite samples, got {targets.size}.")

    mae = metrics.mean_absolute_error(y_true=targets,y_pred=predicts)
    rmse = metrics.mean_squared_error(y_true=targets,y_pred=predicts,squared=False)
    r = scipy.stats.mstats.pearsonr(targets, predicts)[0]

    x = [ [item] for item in predicts]
    lr = LinearRegression()
    lr.fit(X=x,y=targets)
    y_ = lr.predict(x)
    sd = (((targets - y_) ** 2).sum() / (len(targets) - 1)) ** 0.5

    return [mae,rmse,r,sd]

def pseudo_huber_loss(pred, target, delta=1.0):
    diff = pred - target
    loss = delta**2 * (torch.sqrt(1 + (diff / delta)**2) - 1)
    return loss.mean()


def monitor_enabled() -> bool:
    return env_bool("FUSION_ENABLE_MONITOR", False)


def tensor_summary(name, tensor):
    if not monitor_enabled() or tensor is None:
        return {}
    with torch.no_grad():
        try:
            t = tensor.detach()
            if t.numel() == 0:
                return {f"{name}_mean": float("nan")}
            tf = t.float().view(-1)
            finite = torch.isfinite(tf)
            finite_vals = tf[finite]
            out = {
                f"{name}_finite_ratio": float(finite.float().mean().detach().cpu()),
                f"{name}_nan_count": int(torch.isnan(tf).sum().detach().cpu()),
                f"{name}_inf_count": int(torch.isinf(tf).sum().detach().cpu()),
            }
            if finite_vals.numel() == 0:
                out.update({f"{name}_{k}": float("nan") for k in ("mean", "std", "min", "max", "abs_mean", "abs_max")})
                return out
            out.update({
                f"{name}_mean": float(finite_vals.mean().detach().cpu()),
                f"{name}_std": float(finite_vals.std(unbiased=False).detach().cpu()) if finite_vals.numel() > 1 else 0.0,
                f"{name}_min": float(finite_vals.min().detach().cpu()),
                f"{name}_max": float(finite_vals.max().detach().cpu()),
                f"{name}_abs_mean": float(finite_vals.abs().mean().detach().cpu()),
                f"{name}_abs_max": float(finite_vals.abs().max().detach().cpu()),
            })
            if t.dim() >= 2:
                norms = torch.linalg.vector_norm(t.float(), dim=-1).view(-1)
                norms = norms[torch.isfinite(norms)]
                if norms.numel() > 0:
                    out[f"{name}_norm_mean"] = float(norms.mean().detach().cpu())
                    out[f"{name}_norm_std"] = float(norms.std(unbiased=False).detach().cpu()) if norms.numel() > 1 else 0.0
            return out
        except Exception as exc:
            return {f"{name}_summary_error": str(exc)}


def safe_corr(x, y):
    try:
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]
        if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
            return float("nan")
        return float(np.corrcoef(x, y)[0, 1])
    except Exception:
        return float("nan")


def safe_spearman(x, y):
    try:
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]
        if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
            return float("nan")
        return float(scipy.stats.spearmanr(x, y).correlation)
    except Exception:
        return float("nan")


def safe_r2(target, pred):
    try:
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        pred = np.asarray(pred, dtype=np.float64).reshape(-1)
        mask = np.isfinite(target) & np.isfinite(pred)
        target, pred = target[mask], pred[mask]
        if target.size < 2:
            return float("nan")
        denom = np.sum((target - target.mean()) ** 2)
        if denom == 0:
            return float("nan")
        return float(1.0 - np.sum((target - pred) ** 2) / denom)
    except Exception:
        return float("nan")


def quantile_stats(name, values):
    try:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return {}
        qs = np.quantile(arr, [0.01, 0.05, 0.50, 0.95, 0.99])
        return {f"{name}_p01": float(qs[0]), f"{name}_p05": float(qs[1]), f"{name}_p50": float(qs[2]), f"{name}_p95": float(qs[3]), f"{name}_p99": float(qs[4])}
    except Exception:
        return {}


def _regression_metrics(prefix, target, pred):
    err = metrics_reg(targets=target, predicts=pred)
    return {
        f"{prefix}_mae": err[0],
        f"{prefix}_rmse": err[1],
        f"{prefix}_pr": err[2],
        f"{prefix}_sd": err[3],
        f"{prefix}_spearman": safe_spearman(pred, target),
        f"{prefix}_r2": safe_r2(target, pred),
    }


def _batch_pred_metrics(prefix, pred, target):
    if not monitor_enabled():
        return {}
    with torch.no_grad():
        pred_f = pred.detach().float().view(-1)
        target_f = target.detach().float().view(-1)
        rmse = torch.sqrt(F.mse_loss(pred_f, target_f))
        mae = F.l1_loss(pred_f, target_f)
        return {
            f"{prefix}_y_rmse_batch": float(rmse.detach().cpu()),
            f"{prefix}_y_mae_batch": float(mae.detach().cpu()),
            f"{prefix}_y_corr_batch": safe_corr(pred_f.cpu().numpy(), target_f.cpu().numpy()),
        }


def _gather_list_ddp(local_list):
    if not is_dist():
        return [local_list]
    gathered = [None for _ in range(get_world_size())]
    dist.all_gather_object(gathered, local_list)
    return gathered


def _flatten(parts):
    return [x for part in parts for x in (part or [])]


def _dedup_records(records):
    dedup = {}
    for rec in records:
        did = rec.get("dataset_id", None)
        pdbid = rec.get("pdbid", None)
        key = ("did", did) if did is not None else ("pdbid", str(pdbid))
        if key not in dedup:
            dedup[key] = rec
    return list(dedup.values())


def _batch_structure_monitor(data):
    if not monitor_enabled():
        return {}
    out = {}
    try:
        y = data[0].y
        out.update({f"data/{k}": v for k, v in tensor_summary("y", y).items() if isinstance(v, (int, float))})
    except Exception:
        pass
    try:
        lig = data[0]
        if hasattr(lig, "batch") and lig.batch is not None:
            counts = torch.bincount(lig.batch).float()
            out["data/ligand_nodes_mean"] = float(counts.mean().detach().cpu())
            out["data/ligand_nodes_min"] = float(counts.min().detach().cpu())
            out["data/ligand_nodes_max"] = float(counts.max().detach().cpu())
        if hasattr(lig, "edge_index") and lig.edge_index is not None:
            out["data/ligand_edges_total"] = int(lig.edge_index.size(1))
    except Exception:
        pass
    try:
        prot = data[4]
        sb = getattr(prot, "surface_batch_idx", None)
        ab = getattr(prot, "atom_coords_batch", None)
        if sb is not None and sb.numel() > 0:
            c = torch.bincount(sb).float()
            out["data/surface_points_mean"] = float(c.mean().detach().cpu())
            out["data/surface_points_min"] = float(c.min().detach().cpu())
            out["data/surface_points_max"] = float(c.max().detach().cpu())
        if ab is not None and ab.numel() > 0:
            c = torch.bincount(ab).float()
            out["data/atoms_mean"] = float(c.mean().detach().cpu())
            out["data/atoms_min"] = float(c.min().detach().cpu())
            out["data/atoms_max"] = float(c.max().detach().cpu())
        if sb is not None and ab is not None and sb.numel() > 0 and ab.numel() > 0:
            sc = torch.bincount(sb).float()
            ac = torch.bincount(ab, minlength=sc.numel()).float().clamp_min(1.0)
            out["data/surface_atom_ratio_mean"] = float((sc / ac[: sc.numel()]).mean().detach().cpu())
        out["data/surface_coord_abs_max"] = float(prot.surface_coords.float().abs().max().detach().cpu())
        out["data/atom_coord_abs_max"] = float(prot.atom_coords.float().abs().max().detach().cpu())
        normal_norm = torch.linalg.vector_norm(prot.surface_normals.float(), dim=-1)
        out["data/surface_normal_norm_mean"] = float(normal_norm.mean().detach().cpu())
        out["data/surface_normal_norm_std"] = float(normal_norm.std(unbiased=False).detach().cpu()) if normal_norm.numel() > 1 else 0.0
        out["data/surface_normal_norm_min"] = float(normal_norm.min().detach().cpu())
        out["data/surface_normal_norm_max"] = float(normal_norm.max().detach().cpu())
    except Exception:
        pass
    try:
        g = data[6]
        out["data/dgl_num_nodes"] = int(g.num_nodes())
        out["data/dgl_num_edges"] = int(g.num_edges())
        for etype in ("inter_l2p", "inter_p2l"):
            out[f"data/{etype}_edges_total"] = int(g.num_edges(etype))
    except Exception:
        pass
    return out


def _grad_param_monitor(model):
    if not env_bool("FUSION_GRAD_MONITOR", False):
        return {}
    src = unwrap_model(model)
    groups = {
        "ehign": [],
        "mfe": list(getattr(src, "mfe_predictor", nn.Module()).parameters()) if hasattr(src, "mfe_predictor") else [],
        "gate_fusion": list(getattr(src, "gate_fusion", nn.Module()).parameters()) if hasattr(src, "gate_fusion") else [],
    }
    mfe_ids = {id(p) for p in groups["mfe"]}
    gate_ids = {id(p) for p in groups["gate_fusion"]}
    groups["ehign"] = [p for p in src.parameters() if id(p) not in mfe_ids and id(p) not in gate_ids]
    out = {}
    global_sq = 0.0
    max_abs = 0.0
    nonfinite = 0
    first_bad = None
    for name, p in src.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        finite = torch.isfinite(g)
        bad = int((~finite).sum().detach().cpu())
        if bad and first_bad is None:
            first_bad = name
        nonfinite += bad
        gf = g[finite].float()
        if gf.numel() > 0:
            global_sq += float((gf * gf).sum().detach().cpu())
            max_abs = max(max_abs, float(gf.abs().max().detach().cpu()))
    out["grad/global_norm"] = float(global_sq ** 0.5)
    out["grad/max_abs"] = max_abs
    out["grad/nonfinite_count"] = nonfinite
    if first_bad:
        print("NONFINITE_GRAD first_bad_param=", first_bad, flush=True)
    for group_name, params in groups.items():
        grad_sq = 0.0
        param_sq = 0.0
        param_absmax = 0.0
        for p in params:
            if p.grad is not None:
                gf = p.grad.detach().float()
                gf = gf[torch.isfinite(gf)]
                if gf.numel() > 0:
                    grad_sq += float((gf * gf).sum().detach().cpu())
            pf = p.detach().float()
            pf = pf[torch.isfinite(pf)]
            if pf.numel() > 0:
                param_sq += float((pf * pf).sum().detach().cpu())
                param_absmax = max(param_absmax, float(pf.abs().max().detach().cpu()))
        out[f"grad/{group_name}_norm"] = float(grad_sq ** 0.5)
        out[f"param/{group_name}_norm"] = float(param_sq ** 0.5)
        out[f"param/{group_name}_absmax"] = param_absmax
    return out

def _ddp_any_bad(local_bad: bool, device):
    if not is_dist():
        return local_bad
    flag = torch.tensor([1 if local_bad else 0], device=device, dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.SUM)
    return int(flag.item()) > 0


def _broadcast_object_from_main(obj):
    payload = [obj if is_main_process() else None]
    if is_dist():
        dist.broadcast_object_list(payload, src=0)
    return payload[0]


def _parse_best_from_metrics_log(metrics_path: str):
    """Parse historical best metrics from metrics_log.txt lines written by this script."""
    if not os.path.isfile(metrics_path):
        return None
    best = None
    try:
        with open(metrics_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("epoch:"):
                    continue
                parts = line.replace(":", " ").split()
                # format: epoch <e> val_mae <m> val_rmse <r> val_pr <p>
                try:
                    e = int(parts[1])
                    mae = float(parts[3])
                    rmse = float(parts[5])
                    pr = float(parts[7])
                except Exception:
                    continue
                if best is None or rmse < best["best_rmse"]:
                    best = {
                        "best_epoch": e,
                        "best_mae": mae,
                        "best_rmse": rmse,
                        "best_pr": pr,
                    }
    except Exception as exc:
        main_print(f"⚠️ Failed to parse metrics log {metrics_path}: {exc}")
        return None
    return best


def my_train(
    train_loader,
    val_loader,
    test_loader,
    kf_filepath,
    model,
    config,
    batch_size,
    load=False,
    resume=False,
    eval_after_load=False,
    allow_overwrite_best=False,
    train_sampler=None,
    device=None,
):
    main_print('start training')
    learning_rate = env_float("FUSION_LR_EHIGN", 1e-4)
    lr_ehign = env_float("FUSION_LR_EHIGN", 1e-4)
    lr_fusion = env_float("FUSION_LR_FUSION", 1e-4)
    lr_mfe = env_float("FUSION_LR_MFE", 1e-5)
    weight_decay = 1e-6
    if is_main_process():
        wandb_key = os.environ.get("WANDB_API_KEY")
        if wandb_key:
            wandb.login(key=wandb_key)
        else:
            os.environ.setdefault("WANDB_MODE", "offline")
    else:
        os.environ["WANDB_MODE"] = "disabled"
    epochs = env_int("FUSION_MAX_EPOCHS", 300)
    factor = 0.5
    patience=15
    early_stop_patience = 30
    no_improvement_counter = 0
    freeze_mfe = env_bool("FUSION_FREEZE_MFE", False)
    w_phys = env_float("FUSION_W_PHYS", 0.5)
    # os.environ["WANDB_MODE"]="offline"
    # start a new wandb run to track this script
    if is_main_process():
        wandb.init(
            project="DTI_surface_kube",
            config={
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "dataset": "full_PDBind2016",
            "epochs": epochs,
            "factor":factor,
            "patience":patience,
            'early_stop_patience':early_stop_patience,
            "per_rank_batch_size":batch_size,
            "world_size":get_world_size(),
            "global_batch_size":batch_size * get_world_size(),
            "w_phys": w_phys,
            "lr_ehign": lr_ehign,
            "lr_fusion": lr_fusion,
            "lr_mfe": lr_mfe,
            "freeze_mfe": freeze_mfe,
            "load":load
            }
        )
    # optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    # optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    # ============================================================
# 智能分组优化器 (Smart Parameter Grouping)
# ============================================================

    # 1. 获取 MFE 和 Fusion 的参数 ID 集合 (用于比对)
    # map(id, ...) 获取参数在内存中的唯一地址
    src_model = unwrap_model(model)
    if freeze_mfe:
        for p in src_model.mfe_predictor.parameters():
            p.requires_grad = False
    mfe_param_ids = list(map(id, src_model.mfe_predictor.parameters()))
    fusion_modules = get_fusion_modules(model)
    fusion_param_ids = []
    for module in fusion_modules:
        fusion_param_ids.extend(list(map(id, module.parameters())))

    # 2. 筛选出 EHIGN 的参数 (排除法)
    ehign_params = []
    for param in src_model.parameters():
        # 如果参数的 ID 不在 MFE 也不在 Fusion 里，那它就是 EHIGN 的
        if id(param) not in mfe_param_ids and id(param) not in fusion_param_ids:
            ehign_params.append(param)

    # 3. 定义优化器
    optimizer_groups = [
        # --- 主力部队 (正常学习率 1e-4) ---
        {'params': ehign_params, 'lr': lr_ehign},               # EHIGN 部分
        {'params': [param for module in fusion_modules for param in module.parameters()], 'lr': lr_fusion, 'weight_decay': 1e-4}, # 融合层保持跟之前一样的最佳设置
    ]
    if not freeze_mfe:
        optimizer_groups.append({'params': src_model.mfe_predictor.parameters(), 'lr': lr_mfe})
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=weight_decay)
    # optimizer = torch.optim.AdamW([
    #     {'params': model.ehign_module.parameters(), 'lr': learning_rate},
    #     {'params': model.fusion_layer.parameters(), 'lr': learning_rate}, 
    #     {'params': model.mfe_predictor.parameters(), 'lr': learning_rate*0.1}  # <--- 关键！低学习率
    # ], weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode = "min", factor = factor, patience=patience, verbose = True)

    loss_list = []
    best_mae = float('inf')
    best_rmse = float('inf')
    best_pr = float('-inf')
    log_every = env_int("FUSION_LOG_EVERY", 50)
    train_metric_every = env_int("FUSION_TRAIN_METRIC_EVERY", 5)
    overfit_gap_rmse = env_float("FUSION_OVERFIT_GAP_RMSE", 0.5)
    overfit_patience = env_int("FUSION_OVERFIT_PATIENCE", 3)
    overfit_history = []
    grad_log_every = env_int("FUSION_GRAD_LOG_EVERY", 50)
    max_train_steps = env_int("FUSION_MAX_TRAIN_STEPS", 0)
    total_train_steps = 0
    
    # # Define metrics with different step values
    # wandb.define_metric("train_loss", step_metric="train_batch_step")
    # wandb.define_metric("train_loss_epoch", step_metric="epoch_step")
    # wandb.define_metric("val_mae", step_metric="val_step")
    # wandb.define_metric("val_rmse", step_metric="val_step")
    if is_main_process() and not os.path.exists(kf_filepath):
        os.makedirs(kf_filepath)
    if is_dist():
        dist.barrier()
    scaler = GradScaler(enabled=_amp_forward_enabled())  # 初始化 Scaler（AMP 关闭时禁用，避免断言错误）
    best_model_path = os.path.join(kf_filepath, "best_model.pt")
    best_model_finetune_path = os.path.join(kf_filepath, "best_model_finetune.pt")
    last_ckpt_path = os.path.join(kf_filepath, "last_checkpoint.pt")
    metrics_log_path = os.path.join(kf_filepath, "metrics_log.txt")
    start_epoch = 0
    no_improvement_counter = 0

    # RESUME / LOAD policy
    if resume:
        exists = _broadcast_object_from_main(os.path.exists(last_ckpt_path) if is_main_process() else None)
        if not exists:
            raise RuntimeError(
                f"FUSION_RESUME=1 but checkpoint not found: {last_ckpt_path}"
            )
        ckpt = torch.load(last_ckpt_path, map_location=device)
        load_result = src_model.load_state_dict(ckpt["model"], strict=False)
        if load_result.missing_keys or load_result.unexpected_keys:
            main_print(f"⚠️ Resume non-strict load. Missing keys: {load_result.missing_keys}")
            main_print(f"⚠️ Resume non-strict load. Unexpected keys: {load_result.unexpected_keys}")
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        best_rmse = float(ckpt.get("best_rmse", best_rmse))
        best_mae = float(ckpt.get("best_mae", best_mae))
        best_pr = float(ckpt.get("best_pr", best_pr))
        no_improvement_counter = int(ckpt.get("no_improvement_counter", 0))
        loss_list = list(ckpt.get("loss_list", []))
        total_train_steps = int(ckpt.get("total_train_steps", 0))
        start_epoch = int(ckpt["epoch"]) + 1
        if is_dist():
            dist.barrier()
        main_print(
            "RESUME_MODE=resume",
            "checkpoint=", last_ckpt_path,
            "start_epoch=", start_epoch,
            "best_rmse=", best_rmse,
            "best_mae=", best_mae,
            "best_pr=", best_pr,
            flush=True,
        )
    elif load:
        exists = _broadcast_object_from_main(os.path.exists(best_model_path) if is_main_process() else None)
        if not exists:
            raise RuntimeError(f"FUSION_LOAD=1 but checkpoint not found: {best_model_path}")
        ckpt = torch.load(best_model_path, map_location=device)
        load_result = src_model.load_state_dict(ckpt, strict=False)
        if load_result.missing_keys or load_result.unexpected_keys:
            main_print(f"⚠️ Load non-strict. Missing keys: {load_result.missing_keys}")
            main_print(f"⚠️ Load non-strict. Unexpected keys: {load_result.unexpected_keys}")
        parsed = _parse_best_from_metrics_log(metrics_log_path)
        if parsed is not None:
            best_rmse = float(parsed["best_rmse"])
            best_mae = float(parsed["best_mae"])
            best_pr = float(parsed["best_pr"])
        if is_dist():
            dist.barrier()
        main_print(
            "RESUME_MODE=load_best_only",
            "checkpoint=", best_model_path,
            "start_epoch=", start_epoch,
            "best_rmse=", best_rmse,
            "best_mae=", best_mae,
            "best_pr=", best_pr,
            flush=True,
        )
    else:
        main_print(
            "RESUME_MODE=fresh_train",
            "checkpoint=", last_ckpt_path,
            "start_epoch=0",
            flush=True,
        )

    main_print(
        "TRAIN_HPARAM:",
        "w_phys=", w_phys,
        "lr_ehign=", lr_ehign,
        "lr_fusion=", lr_fusion,
        "lr_mfe=", lr_mfe,
        "freeze_mfe=", freeze_mfe,
        "epochs=", epochs,
        flush=True,
    )
    for gi, group in enumerate(optimizer.param_groups):
        main_print(f"OPT_LR group[{gi}]={group.get('lr')}", flush=True)

    if eval_after_load:
        if not load and not resume:
            raise RuntimeError("FUSION_EVAL_AFTER_LOAD=1 requires FUSION_LOAD=1 or FUSION_RESUME=1")
        val_err = my_val(model, val_loader, device, scheduler=None)
        main_print(
            "EVAL_AFTER_LOAD:",
            f"val_mae={val_err['val_mae']:.6f}",
            f"val_rmse={val_err['val_rmse']:.6f}",
            f"val_pr={val_err['val_pr']:.6f}",
            flush=True,
        )
        if is_main_process():
            wandb.finish()
        return

    bad_nonfinite_batches = 0
    for epoch in range(start_epoch, epochs):
        if is_dist() and train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        loss_epoch = torch.zeros((), device=device)
        n = 0
        collect_train_metrics = (epoch % train_metric_every == 0)
        train_records = [] if collect_train_metrics else None
        for data in train_loader:
            local_none = data is None
            global_none = _ddp_any_bad(local_none, device)
            if global_none:
                continue
            data = set_gpu(data, device)
            optimizer.zero_grad(set_to_none=True)

            if epoch == 0 and n == 0 and env_bool("FUSION_ARCH_CHECK_FIRST_BATCH", False):
                try:
                    atom_types = data[4].atom_types
                    atom_features = data[4].atom_features
                    print("ARCH_CHECK atom_types shape:", tuple(atom_types.shape))
                    print("ARCH_CHECK atom_features shape:", tuple(atom_features.shape))
                    print(
                        "ARCH_CHECK atom_features_cat last_dim:",
                        atom_types.shape[-1] + atom_features.shape[-1],
                    )
                except Exception as exc:
                    print("ARCH_CHECK failed:", repr(exc))
            
            try:
                pred_lp = pred_pl = aff = loss = None
                loss_aff = loss_lp = loss_pl = loss_consist = None

                def _forward_loss():
                    nonlocal pred_lp, pred_pl, aff, loss, loss_aff, loss_lp, loss_pl, loss_consist
                    pred_lp, pred_pl, aff = model(data)
                    if torch.isnan(data[0].y).any():
                        print(f"rank={get_rank()} Found NaN in labels", flush=True)
                    loss_aff = F.mse_loss(aff, data[0].y)
                    loss_lp = F.mse_loss(pred_lp, data[0].y)
                    loss_pl = F.mse_loss(pred_pl, data[0].y)
                    loss_consist = F.mse_loss(pred_lp, pred_pl)
                    loss = loss_aff + w_phys * (loss_lp + loss_pl + loss_consist)

                if _amp_forward_enabled():
                    with autocast():
                        _forward_loss()
                else:
                    _forward_loss()

                local_bad = False
                bad_reason = None
                if not torch.isfinite(data[0].y).all():
                    local_bad = True
                    bad_reason = "NONFINITE_LABEL"
                elif not torch.isfinite(pred_lp).all() or not torch.isfinite(pred_pl).all() or not torch.isfinite(aff).all():
                    local_bad = True
                    bad_reason = "NONFINITE_PRED"
                elif not torch.isfinite(loss):
                    local_bad = True
                    bad_reason = "NONFINITE_LOSS"
                elif not all(torch.isfinite(x) for x in (loss_aff, loss_lp, loss_pl, loss_consist)):
                    local_bad = True
                    bad_reason = "NONFINITE_LOSS_TERMS"

                global_bad = _ddp_any_bad(local_bad, device)
                if global_bad:
                    bad_nonfinite_batches += 1
                    if local_bad:
                        identity = _batch_debug_identity(data)
                        print(
                            f"⚠️ rank={get_rank()} {bad_reason}: globally skip batch",
                            "pdbid_list=", identity["pdbid_list"],
                            "dataset_id_list=", identity["dataset_id_list"],
                            flush=True,
                        )
                        if bad_reason == "NONFINITE_LOSS_TERMS":
                            print(
                                "NONFINITE_LOSS_TERMS",
                                "loss_aff=", float(loss_aff.detach().cpu()) if loss_aff is not None else None,
                                "loss_lp=", float(loss_lp.detach().cpu()) if loss_lp is not None else None,
                                "loss_pl=", float(loss_pl.detach().cpu()) if loss_pl is not None else None,
                                "loss_consist=", float(loss_consist.detach().cpu()) if loss_consist is not None else None,
                                flush=True,
                            )
                            try:
                                _save_bad_batch(kf_filepath, data, RuntimeError("NONFINITE_LOSS_TERMS"))
                            except Exception:
                                pass
                    optimizer.zero_grad(set_to_none=True)
                    continue

                loss_epoch = loss_epoch + loss.detach()

                if collect_train_metrics:
                    with torch.no_grad():
                        base = ((pred_lp + pred_pl) / 2).detach().view(-1).cpu().tolist()
                        pred_list = aff.detach().view(-1).cpu().tolist()
                        target_list = data[0].y.detach().view(-1).cpu().tolist()
                        for i in range(len(pred_list)):
                            train_records.append({"pred": float(pred_list[i]), "target": float(target_list[i]), "base": float(base[i])})

                if n % log_every == 0:
                    loss_scalar = float(loss.detach().cpu())
                    main_print('epoch:', epoch, ' i', n, ' loss:', loss_scalar)
                    log_dict = {"train_loss": loss_scalar}
                    if monitor_enabled():
                        with torch.no_grad():
                            y = data[0].y
                            base = (pred_lp + pred_pl) / 2
                            delta = aff - base
                            loss_phys_total = loss_lp + loss_pl + loss_consist
                            eps = 1e-8
                            base_rmse = torch.sqrt(F.mse_loss(base, y))
                            aff_rmse = torch.sqrt(F.mse_loss(aff, y))
                            base_mae = F.l1_loss(base, y)
                            aff_mae = F.l1_loss(aff, y)
                            log_dict.update({
                                "train_batch/loss_total": loss_scalar,
                                "train_batch/loss_aff": float(loss_aff.detach().cpu()),
                                "train_batch/loss_lp": float(loss_lp.detach().cpu()),
                                "train_batch/loss_pl": float(loss_pl.detach().cpu()),
                                "train_batch/loss_consist": float(loss_consist.detach().cpu()),
                                "train_batch/loss_phys_total": float(loss_phys_total.detach().cpu()),
                                "train_batch/loss_aff_ratio": float((loss_aff / (loss.detach().abs() + eps)).detach().cpu()),
                                "train_batch/loss_phys_ratio": float((w_phys * loss_phys_total / (loss.detach().abs() + eps)).detach().cpu()),
                                "train_batch/w_phys": w_phys,
                                "train_batch/base_rmse": float(base_rmse.detach().cpu()),
                                "train_batch/final_rmse": float(aff_rmse.detach().cpu()),
                                "train_batch/lp_pl_gap_mean": float((pred_lp - pred_pl).abs().mean().detach().cpu()),
                                "train_batch/lp_pl_gap_max": float((pred_lp - pred_pl).abs().max().detach().cpu()),
                                "train_batch/lp_pl_corr_batch": safe_corr(pred_lp.detach().cpu().numpy(), pred_pl.detach().cpu().numpy()),
                                "train_batch/final_improve_over_base_rmse": float((base_rmse - aff_rmse).detach().cpu()),
                                "train_batch/final_improve_over_base_mae": float((base_mae - aff_mae).detach().cpu()),
                            })
                            for prefix, tensor in (("aff", aff), ("pred_lp", pred_lp), ("pred_pl", pred_pl), ("base", base), ("final_minus_base", delta)):
                                log_dict.update({f"train_batch/{k}": v for k, v in tensor_summary(prefix, tensor).items() if isinstance(v, (int, float))})
                            for prefix, tensor in (("aff", aff), ("pred_lp", pred_lp), ("pred_pl", pred_pl), ("base", base)):
                                log_dict.update({f"train_batch/{k}": v for k, v in _batch_pred_metrics(prefix, tensor, y).items()})
                            log_dict.update(_batch_structure_monitor(data))
                    monitor = get_model_monitor(model)
                    if monitor:
                        log_dict.update({f"monitor/{k}": v for k, v in monitor.items()})
                    main_wandb_log(log_dict)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    if env_bool("FUSION_GRAD_MONITOR", False) and n % grad_log_every == 0:
                        scaler.unscale_(optimizer)
                        main_wandb_log(_grad_param_monitor(model))
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if env_bool("FUSION_GRAD_MONITOR", False) and n % grad_log_every == 0:
                        main_wandb_log(_grad_param_monitor(model))
                    optimizer.step()
            except RuntimeError as e:
                msg = str(e).lower()
                # 捕获显存溢出错误
                if 'out of memory' in msg and not is_dist():
                    main_print(f"⚠️ [OOM WARNING] Epoch {epoch} 遇到“巨型Batch”，显存爆炸。")
                    main_print("--> 正在跳过此 Batch 并清理缓存...")
                    
                    # 关键步骤：清理显存，否则下一个 Batch 还会炸
                    if pred_lp is not None:
                        del pred_lp
                    if pred_pl is not None:
                        del pred_pl
                    if aff is not None:
                        del aff
                    if loss is not None:
                        del loss
                    del data
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    
                    # 跳过本次循环，继续下一个 Batch
                    continue 
                else:
                    identity = _batch_debug_identity(data)
                    print(
                        "FUSION_BAD_BATCH",
                        "pdbid_list=", identity["pdbid_list"],
                        "dataset_id_list=", identity["dataset_id_list"],
                        flush=True,
                    )
                    try:
                        _save_bad_batch(kf_filepath, data, e)
                    except Exception as save_exc:
                        print("FUSION_BAD_BATCH save failed:", save_exc, flush=True)
                    if env_bool("FUSION_DEBUG_BATCH", False):
                        try:
                            prot = data[4]
                            print(
                                "FUSION_DEBUG_BATCH shapes:",
                                "surface_coords", tuple(prot.surface_coords.shape),
                                "atom_coords", tuple(prot.atom_coords.shape),
                                "surface_batch_idx", tuple(prot.surface_batch_idx.shape),
                                "sb_max", int(prot.surface_batch_idx.max()),
                            )
                            print(
                                "finite surface_coords",
                                torch.isfinite(prot.surface_coords.float()).all().item(),
                                "atom_coords",
                                torch.isfinite(prot.atom_coords.float()).all().item(),
                            )
                        except Exception as _de:
                            print("FUSION_DEBUG_BATCH dump failed:", _de)
                    # CUDA launch failure / assert 后上下文已损坏，不宜在同一进程继续；请勿在此处吞掉异常。
                    raise e
            n += 1
            total_train_steps += 1
            if max_train_steps > 0 and total_train_steps >= max_train_steps:
                main_print(f"FUSION_MAX_TRAIN_STEPS reached: {max_train_steps}", flush=True)
                break
        local_count = torch.tensor(float(n), device=device)
        global_loss_epoch = loss_epoch.detach().clone()
        global_count = local_count.clone()
        if is_dist():
            dist.all_reduce(global_loss_epoch, op=dist.ReduceOp.SUM)
            dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
        effective_n = max(int(global_count.item()), 1)
        if n == 0:
            main_print(f"⚠️ Epoch {epoch} skipped all batches; using zeroed averages to continue.")
        avg_train_loss = float((global_loss_epoch / effective_n).detach().cpu())
        loss_list.append(avg_train_loss)

        log_epoch = {"train_loss_epoch": avg_train_loss, "train_epoch/loss_total": avg_train_loss}
        train_rmse = train_mae = train_pr = train_spearman = train_r2 = None
        if collect_train_metrics and train_records:
            gathered_train = _gather_list_ddp(train_records)
            merged_train = _flatten(gathered_train)
            preds = np.asarray([r["pred"] for r in merged_train], dtype=np.float64)
            targets = np.asarray([r["target"] for r in merged_train], dtype=np.float64)
            train_metrics = _regression_metrics("train_epoch", targets, preds)
            train_mae = train_metrics["train_epoch_mae"]
            train_rmse = train_metrics["train_epoch_rmse"]
            train_pr = train_metrics["train_epoch_pr"]
            train_spearman = train_metrics["train_epoch_spearman"]
            train_r2 = train_metrics["train_epoch_r2"]
            main_print('epoch:', epoch, ' loss:', avg_train_loss, '| train_mae:', train_mae, ' train_rmse:', train_rmse)
            log_epoch.update({"train_mae": train_mae, "train_rmse": train_rmse, "train_pr": train_pr})
            log_epoch.update(train_metrics)
        else:
            main_print('epoch:', epoch, ' loss:', avg_train_loss)
        main_wandb_log(log_epoch)
        if bad_nonfinite_batches > 0 and is_main_process():
            main_print(f"⚠️ NONFINITE summary: skipped {bad_nonfinite_batches} batches so far.", flush=True)

        val_err = my_val(model, val_loader, device, scheduler)
        # val_err = my_val(model, val_loader, device)
        val_mae = val_err["val_mae"]
        val_rmse = val_err["val_rmse"]
        val_pr = val_err["val_pr"]
        # Log validation metrics
        main_wandb_log({"val_mae": val_mae, "val_rmse": val_rmse, "val_pr": val_pr})
        main_wandb_log({k.replace("_", "/", 1) if k.startswith("val_") else k: v for k, v in val_err.items() if isinstance(v, (int, float))})
        if train_rmse is not None:
            gap_rmse = val_rmse - train_rmse
            gap_mae = val_mae - train_mae
            gap_pr = train_pr - val_pr
            main_wandb_log({"overfit/gap_rmse": gap_rmse, "overfit/gap_mae": gap_mae, "overfit/gap_pr": gap_pr})
            overfit_history.append((epoch, train_rmse, val_rmse))
            if len(overfit_history) > overfit_patience + 1:
                overfit_history = overfit_history[-(overfit_patience + 1):]
            val_up_train_down = False
            if len(overfit_history) >= overfit_patience + 1:
                recent = overfit_history[-(overfit_patience + 1):]
                val_up_train_down = all(recent[i + 1][2] > recent[i][2] and recent[i + 1][1] < recent[i][1] for i in range(len(recent) - 1))
            if gap_rmse > overfit_gap_rmse or val_up_train_down:
                main_print("OVERFITTING_WARNING", "gap_rmse=", gap_rmse, "gap_mae=", gap_mae, "gap_pr=", gap_pr, flush=True)
        
        if val_rmse < best_rmse:
            main_print('********save model*********')
            if is_main_process():
                save_best_path = best_model_path
                if load and (not resume) and (not allow_overwrite_best):
                    save_best_path = best_model_finetune_path
                torch.save(src_model.state_dict(), save_best_path)
            best_mae = val_mae
            best_rmse = val_rmse
            best_pr = val_pr
            no_improvement_counter = 0  # Reset counter when improvement is found
            if is_main_process():
                f_log = open(file=os.path.join(kf_filepath, "metrics_log.txt"), mode="a")
                str_log = 'epoch: '+ str(epoch) + ' val_mae: ' + str(val_mae) + ' val_rmse: ' + str(val_rmse)+  ' val_pr: ' + str(val_pr) + '\n'

                f_log.write(str_log)
                f_log.close()
            
            #my_test(test_loader, metadata, kf_filepath, config)
        else:
            no_improvement_counter += 1
            main_print(f'No improvement in {no_improvement_counter} epochs')

        # Save last checkpoint for real resume.
        if is_main_process():
            torch.save(
                {
                    "epoch": epoch,
                    "model": src_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best_rmse": best_rmse,
                    "best_mae": best_mae,
                    "best_pr": best_pr,
                    "no_improvement_counter": no_improvement_counter,
                    "loss_list": loss_list,
                    "total_train_steps": total_train_steps,
                },
                last_ckpt_path,
            )
        if is_dist():
            dist.barrier()
         # Early stopping check
        stop_reason = None
        if no_improvement_counter >= early_stop_patience:
            stop_reason = "early_stop"
        if max_train_steps > 0 and total_train_steps >= max_train_steps:
            stop_reason = "max_train_steps"
        stop_reason = _broadcast_object_from_main(stop_reason)
        if stop_reason:
            if stop_reason == "early_stop":
                main_print(f'Early stopping triggered after {early_stop_patience} epochs without improvement.')
            elif stop_reason == "max_train_steps":
                main_print(f"Stopping after FUSION_MAX_TRAIN_STEPS={max_train_steps}.")
            break
    if is_main_process():
        plt.plot(loss_list)
        plt.ylabel('Loss')
        plt.xlabel("time")
        plt.savefig(kf_filepath+'/loss.png')
        plt.show()
        wandb.finish()

def my_val(model, val_loader, device, scheduler=None):
    val_records = []

    model.eval()
    loss_epoch = torch.zeros((), device=device)
    n = torch.zeros((), device=device, dtype=torch.float32)
    monitor_sum = {}
    monitor_count = 0
    for data in val_loader:
        if data is None:
            continue
        with torch.no_grad():
            data = set_gpu(data, device)
            if _amp_forward_enabled():
                with autocast():
                    pred_lp, pred_pl, aff = model(data)
            else:
                pred_lp, pred_pl, aff = model(data)
            # predict = (pred_lp+pred_pl)/2
            predict = aff
            base = (pred_lp + pred_pl) / 2
            delta = aff - base
            if (not torch.isfinite(predict).all()) or (not torch.isfinite(data[0].y).all()):
                print(f"⚠️ rank={get_rank()} VAL_NONFINITE: skip one validation batch.", flush=True)
                continue
            # predict = model(data)
            loss = F.mse_loss(predict, data[0].y)
            if not torch.isfinite(loss):
                print(f"⚠️ rank={get_rank()} VAL_NONFINITE_LOSS: skip one validation batch.", flush=True)
                continue
            loss_epoch = loss_epoch + loss.detach()
            n += 1

            pred_list = predict.detach().view(-1).cpu().tolist()
            tgt_list = data[0].y.detach().view(-1).cpu().tolist()
            base_list = base.detach().view(-1).cpu().tolist()
            lp_list = pred_lp.detach().view(-1).cpu().tolist()
            pl_list = pred_pl.detach().view(-1).cpu().tolist()
            delta_list = delta.detach().view(-1).cpu().tolist()
            ds_ids, pdbids = _extract_val_ids(data, len(pred_list))
            for i in range(len(pred_list)):
                did = ds_ids[i]
                if did is not None:
                    try:
                        did = int(did)
                    except Exception:
                        did = None
                val_records.append({
                    "dataset_id": did,
                    "pdbid": pdbids[i],
                    "pred": float(pred_list[i]),
                    "target": float(tgt_list[i]),
                    "base": float(base_list[i]),
                    "lp": float(lp_list[i]),
                    "pl": float(pl_list[i]),
                    "delta": float(delta_list[i]),
                })

            monitor = get_model_monitor(model)
            if monitor:
                for k, v in monitor.items():
                    if isinstance(v, (int, float)):
                        monitor_sum[k] = monitor_sum.get(k, 0.0) + float(v)
                monitor_count += 1
    if is_dist():
        dist.all_reduce(loss_epoch, op=dist.ReduceOp.SUM)
        dist.all_reduce(n, op=dist.ReduceOp.SUM)
        mc = torch.tensor(float(monitor_count), device=device)
        dist.all_reduce(mc, op=dist.ReduceOp.SUM)
        monitor_count = int(mc.item())
        for k in list(monitor_sum.keys()):
            ms = torch.tensor(float(monitor_sum.get(k, 0.0)), device=device)
            dist.all_reduce(ms, op=dist.ReduceOp.SUM)
            monitor_sum[k] = float(ms.item())

    if int(n.item()) == 0:
        raise RuntimeError("val_loader produced no valid batches (all None/non-finite).")
    val_loss = float((loss_epoch / n).detach().cpu())

    if is_dist():
        gathered_records = [None for _ in range(get_world_size())]
        dist.all_gather_object(gathered_records, val_records)
        if is_main_process():
            merged_records = _flatten(gathered_records)
            raw_preds = np.asarray([r["pred"] for r in merged_records], dtype=np.float64)
            raw_targets = np.asarray([r["target"] for r in merged_records], dtype=np.float64)
            raw_err = _regression_metrics("raw", raw_targets, raw_preds)
            records = _dedup_records(merged_records)
            targets = np.asarray([r["target"] for r in records], dtype=np.float64)
            preds = np.asarray([r["pred"] for r in records], dtype=np.float64)
            bases = np.asarray([r["base"] for r in records], dtype=np.float64)
            lps = np.asarray([r["lp"] for r in records], dtype=np.float64)
            pls = np.asarray([r["pl"] for r in records], dtype=np.float64)
            deltas = np.asarray([r["delta"] for r in records], dtype=np.float64)
            affinity_err = _regression_metrics("val", targets, preds)
            affinity_err.update(_regression_metrics("val_base", targets, bases))
            affinity_err.update(_regression_metrics("val_lp", targets, lps))
            affinity_err.update(_regression_metrics("val_pl", targets, pls))
            affinity_err["val_final_minus_base_rmse"] = affinity_err["val_rmse"] - affinity_err["val_base_rmse"]
            affinity_err["val_final_minus_base_mae"] = affinity_err["val_mae"] - affinity_err["val_base_mae"]
            affinity_err["val_delta_vs_base_error_corr"] = safe_corr(deltas, targets - bases)
            affinity_err.update(quantile_stats("val_abs_error", np.abs(preds - targets)))
            main_print(
                "VAL_DEDUP:",
                f"raw_n={len(raw_targets)}",
                f"dedup_n={len(preds)}",
                f"raw_rmse={raw_err['raw_rmse']:.6f}",
                f"dedup_rmse={affinity_err['val_rmse']:.6f}",
                f"raw_mae={raw_err['raw_mae']:.6f}",
                f"dedup_mae={affinity_err['val_mae']:.6f}",
                f"raw_pr={raw_err['raw_pr']:.6f}",
                f"dedup_pr={affinity_err['val_pr']:.6f}",
                flush=True,
            )
            if affinity_err["val_final_minus_base_rmse"] > 0 or affinity_err["val_final_minus_base_mae"] > 0:
                main_print("FUSION_NOT_IMPROVING_BASE", "delta_rmse=", affinity_err["val_final_minus_base_rmse"], "delta_mae=", affinity_err["val_final_minus_base_mae"], flush=True)
            if np.isfinite(affinity_err["val_delta_vs_base_error_corr"]) and affinity_err["val_delta_vs_base_error_corr"] <= 0:
                main_print("DELTA_NOT_ALIGNED_WITH_BASE_ERROR", "corr=", affinity_err["val_delta_vs_base_error_corr"], flush=True)
        else:
            affinity_err = None
        affinity_err = _broadcast_object_from_main(affinity_err)
    else:
        records = _dedup_records(val_records)
        targets = np.asarray([r["target"] for r in records], dtype=np.float64)
        preds = np.asarray([r["pred"] for r in records], dtype=np.float64)
        bases = np.asarray([r["base"] for r in records], dtype=np.float64)
        lps = np.asarray([r["lp"] for r in records], dtype=np.float64)
        pls = np.asarray([r["pl"] for r in records], dtype=np.float64)
        deltas = np.asarray([r["delta"] for r in records], dtype=np.float64)
        affinity_err = _regression_metrics("val", targets, preds)
        affinity_err.update(_regression_metrics("val_base", targets, bases))
        affinity_err.update(_regression_metrics("val_lp", targets, lps))
        affinity_err.update(_regression_metrics("val_pl", targets, pls))
        affinity_err["val_final_minus_base_rmse"] = affinity_err["val_rmse"] - affinity_err["val_base_rmse"]
        affinity_err["val_final_minus_base_mae"] = affinity_err["val_mae"] - affinity_err["val_base_mae"]
        affinity_err["val_delta_vs_base_error_corr"] = safe_corr(deltas, targets - bases)
        affinity_err.update(quantile_stats("val_abs_error", np.abs(preds - targets)))

    if scheduler is not None:
        scheduler.step(val_loss)
    main_wandb_log({"val_loss": val_loss})
    main_wandb_log({k.replace("_", "/", 1) if k.startswith("val_") else k: v for k, v in affinity_err.items() if isinstance(v, (int, float))})
    if monitor_count > 0 and is_main_process():
        val_monitor_payload = {
            f"monitor/{k}": v / monitor_count
            for k, v in monitor_sum.items()
        }
        main_wandb_log(val_monitor_payload)
        main_print(
            "VAL_MONITOR",
            " ".join(
                f"{k}={val_monitor_payload.get('monitor/' + k, 0.0):.6f}"
                for k in [
                    "base_mean_abs",
                    "geo_mean_abs",
                    "geo_ratio",
                    "base_ratio",
                    "ehign_norm",
                    "emb_mfe_norm",
                    "delta_gate_mean",
                    "gate_phys_mean",
                    "gate_biattn_mean",
                ]
            ),
            flush=True,
        )

    return affinity_err

# def my_val(model, val_loader, device):
#     p_affinity = []
#     y_affinity = []

#     model.eval()
#     loss_epoch = 0
#     n = 0
#     for data in val_loader:
#         with torch.no_grad():
#             data = set_gpu(data, device)
#             pred_lp, pred_pl = model(data)
#             predict = (pred_lp+pred_pl)/2
#             # predict = model(data)
#             loss = F.mse_loss(predict, data[0].y)
#             loss_epoch += loss.item()
#             n += 1

#             p_affinity.extend(predict.cpu().tolist())
#             y_affinity.extend(data[0].y.cpu().tolist())
#     wandb.log({"val_loss": loss_epoch / n})
#     # print(p_affinity)
#     # print(y_affinity)

#     affinity_err = metrics_reg(targets=y_affinity,predicts=p_affinity)

#     return affinity_err


def my_test(test_loader, metadata, kf_filepath, config):
    p_affinity = []
    y_affinity = []

    m_state_dict = torch.load(os.path.join(kf_filepath, 'best_model.pt'))
    best_model = DTIPredictor(
        node_feat_size=35,
        edge_feat_size=17,
        hidden_feat_size=256,
        metadata=metadata,
        config=config,
        device=device,
        mfe_checkpoint=None,
        layer_num=3,
    ).to(device)
    best_model.load_state_dict(m_state_dict)
    best_model.eval()

    for i, data in enumerate(test_loader, 0):
        with torch.no_grad():
            data = set_gpu(data, device)
            if _amp_forward_enabled():
                with autocast():
                    pred_lp, pred_pl, aff = best_model(data)
            else:
                pred_lp, pred_pl, aff = best_model(data)
            # predict = best_model(data)
            # predict = (pred_lp+pred_pl)/2
            predict = aff
            p_affinity.append(predict.detach())
            y_affinity.append(data[0].y.detach())

    preds = torch.cat([t.view(-1) for t in p_affinity], dim=0).detach().cpu().numpy()
    targets = torch.cat([t.view(-1) for t in y_affinity], dim=0).detach().cpu().numpy()
    affinity_err = metrics_reg(targets=targets, predicts=preds)

    f_log = open(file=(kf_filepath+"/metrics_log.txt"), mode="a")
    str_log = 'mae: '+ str(affinity_err[0]) + ' rmse: '+ str(affinity_err[1]) + ' r: '+ str(affinity_err[2]) +' sd: '+ str(affinity_err[3]) + '\n'
    f_log.write(str_log)
    f_log.close()



if __name__ == '__main__':

    """ Please use the process.py file to preprocess the raw data and set up the training, validation, and test sets """
    use_ddp, rank, local_rank, world_size, device = setup_distributed()
    base_seed = env_int("FUSION_SEED", 100)
    deterministic = env_bool("FUSION_DETERMINISTIC", False)
    # Keep model init reproducible across ranks.
    seed_everything(base_seed, deterministic=deterministic)
    main_print(
        "SEED_CONFIG:",
        "base_seed=", base_seed,
        "deterministic=", deterministic,
        "rank=", rank,
        "world_size=", world_size,
        flush=True,
    )

    config_path = os.path.join(os.path.dirname(__file__), "configs", "config.yml")
    with open(config_path, 'r') as f:
        config = EasyDict(yaml.safe_load(f))

    # DataLoader 多进程在 Linux 默认使用 fork；若主进程已初始化 CUDA，fork 后容易把异步 CUDA 错误放大成
    # “unspecified launch failure”。用 spawn 更稳（代价是启动略慢）。
    num_workers_env = os.environ.get("FUSION_NUM_WORKERS", "").strip()
    if num_workers_env:
        try:
            n_workers = int(num_workers_env)
        except ValueError:
            n_workers = 0
    else:
        n_workers = 0
    if n_workers > 0:
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            # already set by parent/another import
            pass

    # 选卡：在启动本进程**之前**执行 `export CUDA_VISIBLE_DEVICES=物理卡号`；进程内 `cuda:0` 即「可见列表中的第 0 张」
    main_print("=== CUDA / GPU（本进程） ===", flush=True)
    main_print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)"), flush=True)
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        main_print("torch.cuda.device_count() =", n, flush=True)
        for i in range(n):
            main_print(f"  logical cuda:{i}  {torch.cuda.get_device_name(i)}", flush=True)
        try:
            _t = torch.empty(1, device=device, dtype=torch.float32)
            del _t
            main_print(f"{device} 试分配: OK", flush=True)
        except Exception as ex:
            main_print(f"{device} 试分配: FAIL", ex, flush=True)
    else:
        main_print("WARNING: torch.cuda.is_available()=False，将因 model.to(cuda) 失败", flush=True)

    # print("loading data")
    # train_set = PLBA_Dataset('file','./data/train.pkl')
    # val_set = PLBA_Dataset('file', './data/valid.pkl')
    # test_set = PLBA_Dataset('file','./data/test.pkl')
    # metadata = train_set[0][1].metadata()

    # model = LBAPredictor(metadata=metadata, config=config, device=device).to(device)

    # batch_size = 1
    # batch_vars = ["atom_coords", "seq"]
    # train_loader = DataLoader(dataset=train_set, batch_size=batch_size, follow_batch=batch_vars)
    # val_loader = DataLoader(dataset=val_set, batch_size=batch_size, follow_batch=batch_vars)
    # test_loader = DataLoader(dataset=test_set, batch_size=batch_size, follow_batch=batch_vars)
    # print("Preprocessing dataset")
    # train_set = iterate_surface_precompute(train_loader, model.pmn.protein_surface_encoder, device)
    # val_set = iterate_surface_precompute(val_loader, model.pmn.protein_surface_encoder, device)
    # test_set = iterate_surface_precompute(test_loader, model.pmn.protein_surface_encoder, device)

    # batch_size = 16
    # batch_vars = ["atom_coords", "seq"]
    # train_loader = DataLoader(dataset=train_set, batch_size=batch_size, follow_batch=batch_vars, shuffle=True)
    # val_loader = DataLoader(dataset=val_set, batch_size=batch_size, follow_batch=batch_vars, shuffle=True)
    # test_loader = DataLoader(dataset=test_set, batch_size=batch_size, follow_batch=batch_vars, shuffle=False)
    
    # filepath = './output1/'
    # my_train(train_loader, val_loader, test_loader, filepath, model, config)
    load = env_bool("FUSION_LOAD", False)
    resume = env_bool("FUSION_RESUME", False)
    eval_after_load = env_bool("FUSION_EVAL_AFTER_LOAD", False)
    allow_overwrite_best = env_bool("FUSION_ALLOW_OVERWRITE_BEST", False)
    if resume and load:
        main_print("⚠️ Both FUSION_RESUME=1 and FUSION_LOAD=1 set; using RESUME mode.", flush=True)
    if resume:
        load = False
    # dataset_path = './data/PdbBind/pdb_files/'
    # # dataset_path = './data/PdbBind2020/pdb_files/'
    # testset_path = './data/PdbBind/pdb_files/'
    # dataset_path = './data/PdbBind/pdb_files/'
    # dataset_path = './data/pdbbind_opt_sm_filter/pdb_files'
    # train_data_csv = './data/train2020.csv'
    # valid_data_csv = './data/valid2020.csv'
    # train_data_csv = './data/train.csv'
    # valid_data_csv = './data/valid.csv'
    # train_data_csv = './data/train.csv'
    # valid_data_csv = './data/valid.csv'
    # train_data_csv = '/home/lh/workspace/Surface_EHIGN/data/train.csv'
    # valid_data_csv = '/home/lh/workspace/Surface_EHIGN/data/valid.csv'
    _here = os.path.dirname(__file__)
    train_data_csv = os.environ.get(
        "FUSION_TRAIN_CSV",
        "/home/wbw/isgn/cluster_split/train_cluster_split.csv",
    ).strip()
    valid_data_csv = os.environ.get(
        "FUSION_VALID_CSV",
        "/home/wbw/isgn/cluster_split/valid_cluster_split.csv",
    ).strip()
    # 默认沿用仓库内 test.csv；若只做 train/valid，可设 FUSION_TEST_CSV 与 valid 相同，并令 TESTCACHE_DIR=VALIDCACHE_DIR。
    test_data_csv = os.environ.get(
        "FUSION_TEST_CSV",
        os.path.join(_here, "data", "test.csv"),
    ).strip()
    
    mfe_pt_path = './pretrained_MFE/best_model.pt'  # 预训练模型路径
    train_list=pd.read_csv(train_data_csv)
    valid_list=pd.read_csv(valid_data_csv)
    test_list=pd.read_csv(test_data_csv)

    # Cache dirs (required)
    train_cache_dir = os.environ["TRAINCACHE_DIR"]
    valid_cache_dir = os.environ.get("VALIDCACHE_DIR", train_cache_dir)
    test_cache_dir = os.environ.get("TESTCACHE_DIR", valid_cache_dir)

    main_print("csv train:", train_data_csv)
    main_print("csv valid:", valid_data_csv)
    main_print("csv test:", test_data_csv)
    main_print("cache_dir train:", train_cache_dir)
    main_print("cache_dir valid:", valid_cache_dir)
    main_print("cache_dir test:", test_cache_dir)
    main_print(
        "TRAIN_ENV snapshot:",
        "FUSION_FREEZE_DMASIF=", os.environ.get("FUSION_FREEZE_DMASIF"),
        "CUDA_LAUNCH_BLOCKING=", os.environ.get("CUDA_LAUNCH_BLOCKING"),
        "FUSION_BATCH_SIZE=", os.environ.get("FUSION_BATCH_SIZE"),
        "DMASIF_CAP_SURFACE_POINTS=", os.environ.get("DMASIF_CAP_SURFACE_POINTS"),
        "DMASIF_CAP_ATOM_POINTS=", os.environ.get("DMASIF_CAP_ATOM_POINTS"),
        "FUSION_DMASIF_BACKWARD_PROBE=", os.environ.get("FUSION_DMASIF_BACKWARD_PROBE"),
    )
    assert os.path.isdir(train_cache_dir), f"TRAINCACHE_DIR not found: {train_cache_dir}"
    assert os.path.isdir(valid_cache_dir), f"VALIDCACHE_DIR not found: {valid_cache_dir}"
    assert os.path.isdir(test_cache_dir), f"TESTCACHE_DIR not found: {test_cache_dir}"
    global_batch_size = env_int("FUSION_BATCH_SIZE", 32)
    if use_ddp:
        if global_batch_size % world_size != 0:
            raise RuntimeError(
                f"FUSION_BATCH_SIZE must be divisible by WORLD_SIZE: "
                f"{global_batch_size=} {world_size=}"
            )
        batch_size = global_batch_size // world_size
    else:
        batch_size = global_batch_size
    num_workers = env_int("FUSION_NUM_WORKERS", 8)
    main_print(
        "BATCH_CONFIG:",
        "global_batch_size=", global_batch_size,
        "per_rank_batch_size=", batch_size,
        "world_size=", world_size,
        "rank=", rank,
        "local_rank=", local_rank,
        flush=True,
    )
    main_print("loading train data")
    train_set = Com_Dataset(train_list, graph_type='Graph_EHIGN', dis_threshold=5., create=True, surf=False, cache_dir=train_cache_dir)
    val_set = Com_Dataset(valid_list, graph_type='Graph_EHIGN', dis_threshold=5., create=True, surf=False, cache_dir=valid_cache_dir)
    test_set = Com_Dataset(test_list, graph_type='Graph_EHIGN', dis_threshold=5., create=True, surf=False, cache_dir=test_cache_dir)
    if is_main_process():
        _report_pt_cache_alignment(train_cache_dir, train_list, "train")
        _report_pt_cache_alignment(valid_cache_dir, valid_list, "valid")

    metadata = None
    model = DTIPredictor(
        node_feat_size=35,
        edge_feat_size=17,
        hidden_feat_size=256,
        layer_num=3,
        metadata=metadata,
        config=config,
        mfe_checkpoint=None,
        device=device,
    ).to(device)


    def count_parameters(model):
        src_model = model.module if hasattr(model, "module") else model

        total = sum(p.numel() for p in src_model.parameters())
        trainable = sum(p.numel() for p in src_model.parameters() if p.requires_grad)
        frozen = total - trainable

        print(f"Total params:     {total:,} ({total / 1e6:.3f} M)")
        print(f"Trainable params: {trainable:,} ({trainable / 1e6:.3f} M)")
        print(f"Frozen params:    {frozen:,} ({frozen / 1e6:.3f} M)")
    # 统计模型参数大小
    if is_main_process():
        count_parameters(model)


    if use_ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
        )
        main_print(
            f"DDP enabled: world_size={world_size} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')}",
            flush=True,
        )
    use_dp = env_bool("FUSION_USE_DATAPARALLEL", False) and not use_ddp
    if use_dp:
        n_visible = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if n_visible > 1:
            model = nn.DataParallel(model, device_ids=list(range(n_visible)))
            print(
                f"✅ DataParallel enabled on logical GPUs: {list(range(n_visible))} "
                f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')})",
                flush=True,
            )
        else:
            print(
                f"⚠️ FUSION_USE_DATAPARALLEL=1 but visible GPU count={n_visible}; continue single-GPU.",
                flush=True,
            )
    # After model init/wrap, switch to rank-specific training seed.
    train_seed = base_seed + rank
    seed_everything(train_seed, deterministic=deterministic)
    loader_generator = torch.Generator()
    loader_generator.manual_seed(base_seed + rank)
    main_print(
        "SEED_CONFIG:",
        "FUSION_SEED=", os.environ.get("FUSION_SEED", "100"),
        "FUSION_DETERMINISTIC=", os.environ.get("FUSION_DETERMINISTIC", "0"),
        "base_seed=", base_seed,
        "train_seed=", train_seed,
        "rank=", rank,
        "local_rank=", local_rank,
        "world_size=", world_size,
        flush=True,
    )
    run_name = os.environ.get("FUSION_RUN_NAME", "").strip()
    if not run_name:
        run_name = f"talpha_lba_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    filepath = os.environ.get("FUSION_OUTPUT_DIR", f".fusion/runs/{run_name}")
    if is_main_process():
        os.makedirs(filepath, exist_ok=True)
    if is_dist():
        dist.barrier()
    log_file = setup_run_logging(filepath, run_name) if is_main_process() else None
    main_print(f"📁 Output directory: {filepath}")
    train_sampler = DistributedSampler(
        train_set,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True,
        seed=base_seed,
    ) if use_ddp else None
    val_sampler = DistributedSampler(
        val_set,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        drop_last=False,
        seed=base_seed,
    ) if use_ddp else None
    test_sampler = DistributedSampler(
        test_set,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        drop_last=False,
        seed=base_seed,
    ) if use_ddp else None

    def _make_loader(ds, shuffle: bool, drop_last: bool, sampler=None):
        kwargs = dict(
            dataset=ds,
            batch_size=batch_size,
            collate_fn=collate_fn,
            shuffle=False if sampler is not None else shuffle,
            sampler=sampler,
            drop_last=drop_last,
            num_workers=num_workers,
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=loader_generator,
        )
        if num_workers > 0:
            kwargs.update(dict(persistent_workers=True, prefetch_factor=2))
            # 强制使用 spawn，上下文与 set_start_method 对齐
            try:
                kwargs["multiprocessing_context"] = "spawn"
            except Exception:
                pass
        return DataLoader(**kwargs)

    train_loader = _make_loader(train_set, shuffle=True, drop_last=True, sampler=train_sampler)
    val_loader = _make_loader(val_set, shuffle=False, drop_last=False, sampler=val_sampler)
    test_loader = _make_loader(test_set, shuffle=False, drop_last=False, sampler=test_sampler)

    startup_check = env_bool("FUSION_STARTUP_CHECK", False)
    if startup_check:
        try:
            n_batches = int(os.environ.get("FUSION_STARTUP_N_BATCHES", "1").strip())
        except ValueError:
            n_batches = 1
        n_batches = max(1, n_batches)

        ok = 0
        fail = 0
        seen = 0
        for _b in train_loader:
            local_none = _b is None
            global_none = _ddp_any_bad(local_none, device)
            if global_none:
                continue
            seen += 1
            prot = _b[4]
            lig = _b[0]
            pro_seq = _b[2]
            main_print(f"STARTUP_CHECK batch={seen}/{n_batches}", flush=True)
            main_print("ARCH_CHECK atom_types shape:", tuple(prot.atom_types.shape))
            main_print("ARCH_CHECK atom_features shape:", tuple(prot.atom_features.shape))
            main_print("ARCH_CHECK surface_batch_idx unique:", torch.unique(prot.surface_batch_idx).cpu().tolist())
            main_print("ARCH_CHECK rdkit_vector shape:", tuple(lig.rdkit_vector.shape))
            main_print("ARCH_CHECK roberta_vector shape:", tuple(lig.roberta_vector.shape))
            main_print("ARCH_CHECK esm_vector shape:", tuple(pro_seq.seq.shape))

            main_print("STARTUP_CHECK: moving batch to GPU...", flush=True)
            data_gpu = None
            try:
                data_gpu = set_gpu(_b, device)
                main_print("STARTUP_CHECK: running model(data)...", flush=True)
                if _amp_forward_enabled():
                    with autocast():
                        _ = model(data_gpu)
                else:
                    _ = model(data_gpu)
                ok += 1
                main_print("STARTUP_CHECK OK", flush=True)
            except Exception as e:
                fail += 1
                print(f"rank={rank} STARTUP_CHECK FAIL:", type(e).__name__, e, flush=True)
                raise
            finally:
                try:
                    del data_gpu
                except Exception:
                    pass
                torch.cuda.empty_cache()

            if ok + fail >= n_batches:
                break

        if ok + fail == 0:
            raise RuntimeError(
                "train_loader produced no valid batches (collate_fn got only None samples). "
                "Cause: missing <TRAINCACHE_DIR>/<pdbid>.pt for rows in FUSION_TRAIN_CSV, "
                "or torch.load/schema errors (run with FUSION_CACHE_TRACE_LOAD_ERRORS=1). "
                "Align TRAINCACHE_DIR with preprocess output or fix CSV pdbid casing (files use lowercase)."
            )

        main_print(f"STARTUP_CHECK SUMMARY ok={ok} fail={fail}", flush=True)
        # Exit early by design: this mode is for quick CUDA/knn/dMaSIF sanity checks.
        cleanup_distributed()
        sys.exit(0)
    
    my_train(
        train_loader,
        val_loader,
        test_loader,
        filepath,
        model,
        config,
        batch_size,
        load=load,
        resume=resume,
        eval_after_load=eval_after_load,
        allow_overwrite_best=allow_overwrite_best,
        train_sampler=train_sampler,
        device=device,
    )

    try:
        if log_file is not None:
            log_file.close()
    except Exception:
        pass
    cleanup_distributed()
