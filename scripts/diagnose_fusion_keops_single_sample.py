#!/usr/bin/env python3
"""
单样本顺序扫描：定位 T-ALPHA (dMaSIF/KeOps) + EHIGN 融合训练中的首个 CUDA/KeOps 崩溃样本。

用法（需与训练一致的环境变量，如 TRAINCACHE_DIR）:
  CUDA_VISIBLE_DEVICES=0 python scripts/diagnose_fusion_keops_single_sample.py \\
    --csv $FUSION_TRAIN_CSV --cache-dir $TRAINCACHE_DIR --device cuda:0

模式:
  --mode fusion   整网 DTIPredictor（默认，最贴近训练）
  --mode mfe      仅 MFE/dMaSIF 分支（隔离 EHIGN）

注意: 若出现 CUDA_ERROR_ILLEGAL_ADDRESS，当前进程 GPU 上下文可能已损坏，
      请结束进程后重新运行；不要在同一进程内继续扫下一项。

环境变量（与 train_talpha_delta_only.py 对齐）:
  FUSION_DISABLE_AMP_FORWARD / FUSION_DISABLE_TRAIN_AUTOCAST — 关闭整网 autocast
  DMASIF_CAP_SURFACE_POINTS / DMASIF_CAP_ATOM_POINTS — 点数上限（与训练 cap 一致）
  FUSION_CAT_ATOM_ON_CPU — 与训练一致
  FUSION_FREEZE_DMASIF — 与训练一致
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from easydict import EasyDict
from torch.cuda.amp import autocast

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from binding_data import Com_Dataset, collate_fn  # noqa: E402
from models.talpha_delta_only.model import DTIPredictor  # noqa: E402


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.environ.get(name, "").strip().lower()
    if not v:
        return default
    if v in {"1", "true", "yes", "y", "on"}:
        return True
    if v in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _amp_forward_enabled() -> bool:
    if _env_bool("FUSION_DISABLE_AMP_FORWARD", False):
        return False
    if _env_bool("FUSION_DISABLE_TRAIN_AUTOCAST", False):
        return False
    return True


def set_gpu(data: Tuple[Any, ...], device: torch.device):
    return [g.to(device, non_blocking=True) for g in data]


def sample_stats(bg: Tuple[Any, ...], pdbid: str) -> Dict[str, Any]:
    ligand_batch = bg[0]
    protein = bg[4]
    protein_graph = bg[5]
    ehign = bg[6]
    coords = getattr(protein_graph, "node_coords", protein_graph.x)

    def _finite(t: Optional[torch.Tensor]) -> Tuple[bool, int]:
        if t is None or not isinstance(t, torch.Tensor):
            return True, 0
        ok = bool(torch.isfinite(t.float()).all().item())
        return ok, int(t.numel())

    ok_surf, _ = _finite(getattr(protein, "surface_coords", None))
    ok_norm, _ = _finite(getattr(protein, "surface_normals", None))
    ok_atom, _ = _finite(getattr(protein, "atom_coords", None))
    ok_acb = _finite(getattr(protein, "atom_coords_batch", None))[0]
    ok_sbi = _finite(getattr(protein, "surface_batch_idx", None))[0]

    n_surf = int(getattr(protein, "surface_coords").size(0)) if hasattr(protein, "surface_coords") else 0
    n_atom = int(protein.atom_coords.size(0)) if hasattr(protein, "atom_coords") else 0
    n_lig = int(ligand_batch.x.size(0))
    n_pg = int(coords.size(0))

    etypes = getattr(ehign, "canonical_etypes", None)
    ecounts = {}
    if etypes is not None:
        for et in etypes:
            try:
                ecounts[str(et)] = int(ehign.number_of_edges(etype=et))
            except Exception:
                ecounts[str(et)] = -1

    return {
        "pdbid": pdbid,
        "n_surface": n_surf,
        "n_atoms": n_atom,
        "n_ligand_nodes": n_lig,
        "n_protein_graph_nodes": n_pg,
        "finite_surface": ok_surf,
        "finite_surface_normals": ok_norm,
        "finite_atom_coords": ok_atom,
        "finite_atom_coords_batch": ok_acb,
        "finite_surface_batch_idx": ok_sbi,
        "ehign_edge_counts": ecounts,
    }


def run_step(
    model: DTIPredictor,
    bg_gpu: Tuple[Any, ...],
    mode: str,
    use_amp: bool,
    do_backward: bool,
    w_phys: float,
) -> None:
    """执行 forward；可选 backward（与 train_talpha_delta_only 损失形式一致）。"""
    target = bg_gpu[0].y

    def _forward_loss_full():
        if use_amp:
            with autocast():
                pred_lp, pred_pl, aff = model(bg_gpu)
        else:
            pred_lp, pred_pl, aff = model(bg_gpu)
        loss_aff = F.mse_loss(aff, target)
        loss_lp = F.mse_loss(pred_lp, target)
        loss_pl = F.mse_loss(pred_pl, target)
        loss_consist = F.mse_loss(pred_lp, pred_pl)
        loss = loss_aff + w_phys * (loss_lp + loss_pl + loss_consist)
        return loss

    def _forward_loss_mfe():
        # 与 DTIPredictor.forward 中 MFE 段一致：显式关闭 autocast，避免 KeOps 混精
        with torch.cuda.amp.autocast(enabled=False):
            pred_mfe, emb_mfe = model.mfe_predictor(bg_gpu, return_aux=True)
        if emb_mfe.dtype != torch.float32:
            emb_mfe = emb_mfe.float()
        return F.mse_loss(pred_mfe.view(-1), target.view(-1))

    if mode == "fusion":
        loss = _forward_loss_full()
    elif mode == "mfe":
        loss = _forward_loss_mfe()
    else:
        raise ValueError(mode)

    if do_backward:
        loss.backward()


def main() -> None:
    parser = argparse.ArgumentParser(description="单样本 KeOps/dMaSIF/EHIGN 崩溃定位")
    parser.add_argument("--csv", type=str, default=os.environ.get("FUSION_TRAIN_CSV", "").strip())
    parser.add_argument("--cache-dir", type=str, default=os.environ.get("TRAINCACHE_DIR", "").strip())
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=os.environ.get("FUSION_DATASET_PDB_ROOT", "./data/PdbBind/pdb_files/"),
        help="与 Com_Dataset 的 dataset_path 一致（仅签名需要）",
    )
    parser.add_argument("--config", type=str, default=os.path.join(_REPO_ROOT, "configs", "config.yml"))
    parser.add_argument("--mfe-checkpoint", type=str, default="./pretrained_MFE/best_model.pt")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--mode", choices=("fusion", "mfe"), default="fusion")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=-1, help="-1 表示到最后")
    parser.add_argument("--pdb", type=str, default="", help="只跑指定 pdbid（忽略 start/end）")
    parser.add_argument("--no-backward", action="store_true", help="只做 forward（不触发 KeOps 反传）")
    parser.add_argument(
        "--force-amp",
        action="store_true",
        help="无视 FUSION_DISABLE_AMP_FORWARD，强制对整网使用 autocast(fusion 模式)",
    )
    parser.add_argument("--sync", action="store_true", help="每步 torch.cuda.synchronize()")
    parser.add_argument(
        "--model-train",
        action="store_true",
        help="使用 model.train()（batch=1 时 BatchNorm 会报错；默认 eval() 便于单样本扫描）",
    )
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()

    if not args.csv or not os.path.isfile(args.csv):
        print("ERROR: 请指定 --csv 或设置 FUSION_TRAIN_CSV")
        sys.exit(2)
    if not args.cache_dir or not os.path.isdir(args.cache_dir):
        print("ERROR: 请指定 --cache-dir 或设置 TRAINCACHE_DIR")
        sys.exit(2)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available() and "cuda" in str(device):
        print("WARNING: CUDA 不可用，将用 CPU（KeOps/CUDA 问题无法复现）")

    df = pd.read_csv(args.csv)
    if "pdbid" not in df.columns:
        print("ERROR: CSV 需包含 pdbid 列")
        sys.exit(2)

    full_set = Com_Dataset(
        args.dataset_path,
        df,
        graph_type="Graph_EHIGN",
        dis_threshold=5.0,
        create=True,
        surf=False,
        cache_dir=args.cache_dir,
    )

    if args.pdb:
        pdb_l = args.pdb.strip().lower()
        try:
            idx0 = full_set.protein_list.index(pdb_l)
        except ValueError:
            print(f"ERROR: pdbid {args.pdb!r} 不在 CSV/cache 列表中")
            sys.exit(2)
        indices = [idx0]
    else:
        n = len(full_set)
        end = n if args.end < 0 else min(args.end, n)
        indices = list(range(max(0, args.start), end))

    with open(args.config, "r", encoding="utf-8") as f:
        config = EasyDict(yaml.safe_load(f))

    mfe_path = args.mfe_checkpoint if os.path.isfile(args.mfe_checkpoint) else None
    if mfe_path is None:
        print("⚠️ MFE checkpoint 不存在，从零初始化（与训练不一致时可能影响复现）")

    model = DTIPredictor(
        node_feat_size=35,
        edge_feat_size=17,
        hidden_feat_size=256,
        layer_num=3,
        metadata=None,
        config=config,
        device=device,
        mfe_checkpoint=mfe_path,
    ).to(device)
    if args.model_train:
        model.train()
    else:
        model.eval()

    use_amp = _amp_forward_enabled() if not args.force_amp else True
    do_backward = not args.no_backward

    print("=" * 72)
    print(f"csv={args.csv}")
    print(f"cache_dir={args.cache_dir}")
    print(
        f"mode={args.mode}  device={device}  backward={do_backward}  amp_forward={use_amp}  "
        f"model={'train' if args.model_train else 'eval'}"
    )
    print(f"indices: {len(indices)} 从 {indices[0] if indices else '—'} …")
    print("=" * 72)

    for k, i in enumerate(indices):
        pdbid = full_set.protein_list[i]
        raw = full_set[i]
        if raw is None:
            print(f"[{k+1}/{len(indices)}] SKIP {pdbid}  (cache 缺失或加载失败)")
            continue

        batch = collate_fn([raw])
        if batch is None:
            print(f"[{k+1}/{len(indices)}] SKIP {pdbid}  (collate None)")
            continue

        stats = sample_stats(batch, pdbid)
        print(
            f"[{k+1}/{len(indices)}] {pdbid}  "
            f"surf={stats['n_surface']} atoms={stats['n_atoms']} "
            f"lig={stats['n_ligand_nodes']} pg={stats['n_protein_graph_nodes']}"
        )

        try:
            bg_gpu = set_gpu(batch, device)
            if args.sync and torch.cuda.is_available():
                torch.cuda.synchronize()

            run_step(
                model=model,
                bg_gpu=bg_gpu,
                mode=args.mode,
                use_amp=use_amp,
                do_backward=do_backward,
                w_phys=0.5,
            )

            if args.sync and torch.cuda.is_available():
                torch.cuda.synchronize()

            print(f"    OK {pdbid}")
            model.zero_grad(set_to_none=True)
        except Exception as e:
            msg = str(e).lower()
            print(f"\n*** FAIL pdbid={pdbid} index={i}")
            print(f"    stats: {stats}")
            traceback.print_exc()
            if "illegal address" in msg or "cuda" in msg:
                print(
                    "\n提示: CUDA 非法访问后请勿在同一 Python 进程中继续训练/扫描；"
                    "请重启进程并先记录上述 pdbid。"
                )
            sys.exit(1)

    print("\n全部样本在本设置下完成，未发现异常。")


if __name__ == "__main__":
    main()
