import math
import torch
import torch.nn as nn
import torch.nn as nn
from dgl.nn.pytorch import edge_softmax
import dgl
from CIGConv import CIGConv
from NIGConv import NIGConv
from HGC import HeteroGraphConv
import torch.nn.functional as F
import numpy as np
import os
import sys

from models.talpha_delta_only.talpha_branches_original import TAlphaProteinLigandPathways


def _monitor_enabled():
    return os.environ.get("FUSION_ENABLE_MONITOR", "").strip().lower() in {"1", "true", "yes", "y", "on"}


def _stat(name, tensor):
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
            f"{name}_min": float(finite.min().detach().cpu()),
            f"{name}_max": float(finite.max().detach().cpu()),
            f"{name}_abs_mean": float(finite.abs().mean().detach().cpu()),
            f"{name}_abs_max": float(finite.abs().max().detach().cpu()),
        }
        if t.dim() >= 2:
            n = torch.linalg.vector_norm(t, dim=-1).reshape(-1)
            n = n[torch.isfinite(n)]
            if n.numel() > 0:
                out[f"{name}_norm_mean"] = float(n.mean().detach().cpu())
                out[f"{name}_norm_std"] = float(n.std(unbiased=False).detach().cpu()) if n.numel() > 1 else 0.0
        return out


def _corr(x, y):
    with torch.no_grad():
        x = x.detach().float().reshape(-1)
        y = y.detach().float().reshape(-1)
        mask = torch.isfinite(x) & torch.isfinite(y)
        x, y = x[mask], y[mask]
        if x.numel() < 2 or x.std(unbiased=False) == 0 or y.std(unbiased=False) == 0:
            return float("nan")
        return float(torch.corrcoef(torch.stack([x, y]))[0, 1].detach().cpu())

class TAlphaPathwaysPredictor(torch.nn.Module):
    """T-ALPHA protein/ligand pathways (copied) + bidirectional cross-attention."""

    def __init__(self, config, device):
        super().__init__()
        # Ensure local copied `src/` package is importable.
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        use_cuda = torch.cuda.is_available() and ("cuda" in str(device))
        self.branches = TAlphaProteinLigandPathways(
            device="cuda" if use_cuda else "cpu",
            batch_norm=True,
        )

        self.prot_to_lig_attn = nn.MultiheadAttention(
            embed_dim=64, num_heads=8, dropout=0.1, batch_first=True
        )
        self.lig_to_prot_attn = nn.MultiheadAttention(
            embed_dim=64, num_heads=8, dropout=0.1, batch_first=True
        )
        self.prot_token_norm = nn.LayerNorm(64)
        self.lig_token_norm = nn.LayerNorm(64)

        self.talpha_token_len = 128
        self.protein_token_downsample = nn.AdaptiveAvgPool1d(self.talpha_token_len)
        self.ligand_token_downsample = nn.AdaptiveAvgPool1d(self.talpha_token_len)

        self.protein_token_projector = nn.Sequential(
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.ligand_token_projector = nn.Sequential(
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        self.out = nn.Sequential(
            nn.Linear(256 + 256, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, data, return_aux=False):
        g_l = data[0]
        pro_seq = data[2]
        protein = data[4]
        protein_graph = data[5]

        # Build the exact T-ALPHA input dict schema expected by the copied branches.
        # Note: In our training cache, ligand/protein graphs are stored as PyG Batch with
        # - ligand: x/pos/edge_index/edge_attr
        # - protein_graph: node_feats/node_coords(or x)/edge_index/edge_attr
        atom_types = getattr(protein, "atom_types", None)
        atom_features = getattr(protein, "atom_features", None)
        if atom_types is None or atom_features is None:
            raise RuntimeError("protein atom/surface batch must provide atom_types and atom_features")
        # 部分共享 GPU / 驱动下 GPU 上对大包做 float+cat 会触发虚假 launch failure；可用 FUSION_CAT_ATOM_ON_CPU=1 先在 CPU 拼接再迁回。
        _cpu_cat = os.environ.get("FUSION_CAT_ATOM_ON_CPU", "").strip().lower() in ("1", "true", "yes", "on")
        if _cpu_cat:
            dev = atom_types.device
            atom_features_cat = torch.cat(
                [atom_types.detach().float().cpu(), atom_features.detach().float().cpu()], dim=-1
            ).to(device=dev, dtype=torch.float32, non_blocking=True)
        else:
            atom_features_cat = torch.cat([atom_types.float(), atom_features.float()], dim=-1)

        ligand_graph = type(g_l)(
            node_feats=g_l.x,
            node_coords=g_l.pos,
            edge_index=g_l.edge_index,
            edge_attr=g_l.edge_attr,
        )

        talpha_data = {
            "esm_vector": pro_seq.seq,
            "rdkit_vector": g_l.rdkit_vector,
            "roberta_vector": g_l.roberta_vector,
            "atom_coords_batch": getattr(protein, "atom_coords_batch", None),
            "atom_coords": protein.atom_coords,
            "atom_features": atom_features_cat,
            "surface_coords": protein.surface_coords,
            "surface_normals": protein.surface_normals,
            "surface_batch_idx": getattr(protein, "surface_batch_idx", getattr(protein, "surface_batch_idx", None)),
            "protein_graph": protein_graph,
            "protein_graph_batch": getattr(protein_graph, "batch", None),
            "ligand_graph": ligand_graph,
            "ligand_graph_batch": getattr(g_l, "batch", None),
            "pdbid_list": getattr(protein, "pdbid_list", getattr(g_l, "pdbid_list", None)),
            "dataset_id_list": getattr(protein, "dataset_id_list", getattr(g_l, "dataset_id_list", None)),
        }

        # Ensure vectors are 2D [B, D] (copied T-ALPHA expects this).
        if talpha_data["esm_vector"].dim() == 1:
            talpha_data["esm_vector"] = talpha_data["esm_vector"].unsqueeze(0)
        if talpha_data["rdkit_vector"].dim() == 1:
            talpha_data["rdkit_vector"] = talpha_data["rdkit_vector"].unsqueeze(0)
        if talpha_data["roberta_vector"].dim() == 1:
            talpha_data["roberta_vector"] = talpha_data["roberta_vector"].unsqueeze(0)

        batch_size = int(talpha_data["esm_vector"].shape[0])

        # Batch vectors MUST be present for batch_size>1; otherwise ranges will be wrong.
        missing = [k for k in ("atom_coords_batch", "surface_batch_idx", "protein_graph_batch", "ligand_graph_batch") if talpha_data[k] is None]
        if missing and batch_size > 1:
            raise RuntimeError(
                f"Missing batch vectors {missing} for batch_size={batch_size}. "
                "This would silently mix samples. Fix collate_fn to always set them."
            )

        # For batch_size==1 only, we can safely default to all-zeros.
        if talpha_data["atom_coords_batch"] is None:
            talpha_data["atom_coords_batch"] = torch.zeros(
                (talpha_data["atom_coords"].size(0),), dtype=torch.long, device=talpha_data["atom_coords"].device
            )
        if talpha_data["surface_batch_idx"] is None:
            talpha_data["surface_batch_idx"] = torch.zeros(
                (talpha_data["surface_coords"].size(0),), dtype=torch.long, device=talpha_data["surface_coords"].device
            )
        if talpha_data["protein_graph_batch"] is None:
            coords = getattr(protein_graph, "node_coords", protein_graph.x)
            talpha_data["protein_graph_batch"] = torch.zeros(
                (coords.size(0),), dtype=torch.long, device=coords.device
            )
        if talpha_data["ligand_graph_batch"] is None:
            talpha_data["ligand_graph_batch"] = torch.zeros(
                (g_l.x.size(0),), dtype=torch.long, device=g_l.x.device
            )

        # Length checks (hard fail to avoid KeOps/dMaSIF ranges corruption).
        if talpha_data["atom_coords_batch"].numel() != talpha_data["atom_coords"].size(0):
            raise RuntimeError("atom_coords_batch length mismatch")
        if talpha_data["surface_batch_idx"].numel() != talpha_data["surface_coords"].size(0):
            raise RuntimeError("surface_batch_idx length mismatch")
        coords = getattr(protein_graph, "node_coords", protein_graph.x)
        if talpha_data["protein_graph_batch"].numel() != coords.size(0):
            raise RuntimeError("protein_graph_batch length mismatch")
        if talpha_data["ligand_graph_batch"].numel() != g_l.x.size(0):
            raise RuntimeError("ligand_graph_batch length mismatch")

        runtime_device = g_l.x.device
        self.branches.device = runtime_device
        if hasattr(self.branches, "protein_surface_model"):
            setattr(self.branches.protein_surface_model, "device", runtime_device)
        if hasattr(self.branches, "protein_graph_model"):
            setattr(self.branches.protein_graph_model, "device", runtime_device)
        if hasattr(self.branches, "ligand_graph_model"):
            setattr(self.branches.ligand_graph_model, "device", runtime_device)

        protein_tokens, ligand_tokens = self.branches(talpha_data)

        if self.talpha_token_len != 512:
            protein_tokens = self.protein_token_downsample(
                protein_tokens.transpose(1, 2)
            ).transpose(1, 2)

            ligand_tokens = self.ligand_token_downsample(
                ligand_tokens.transpose(1, 2)
            ).transpose(1, 2)

        protein_tokens_before_attn = protein_tokens
        ligand_tokens_before_attn = ligand_tokens
        prot_ctx, _ = self.prot_to_lig_attn(
            query=protein_tokens,
            key=ligand_tokens,
            value=ligand_tokens,
            need_weights=False,
        )
        lig_ctx, _ = self.lig_to_prot_attn(
            query=ligand_tokens,
            key=protein_tokens,
            value=protein_tokens,
            need_weights=False,
        )

        protein_tokens = self.prot_token_norm(protein_tokens + prot_ctx)
        ligand_tokens = self.lig_token_norm(ligand_tokens + lig_ctx)

        protein_embedding = self.protein_token_projector(protein_tokens.mean(dim=1))
        ligand_embedding = self.ligand_token_projector(ligand_tokens.mean(dim=1))

        emb = torch.cat((protein_embedding, ligand_embedding), dim=1)
        out = self.out(emb).view(-1)

        if _monitor_enabled():
            with torch.no_grad():
                eps = 1e-8
                self.latest_monitor = {}
                branch_monitor = getattr(self.branches, "latest_monitor", {})
                if isinstance(branch_monitor, dict):
                    self.latest_monitor.update({f"talpha/{k}": v for k, v in branch_monitor.items() if isinstance(v, (int, float))})
                self.latest_monitor.update({
                    **_stat("talpha/protein_tokens", protein_tokens),
                    **_stat("talpha/ligand_tokens", ligand_tokens),
                    **_stat("talpha/protein_embedding", protein_embedding),
                    **_stat("talpha/ligand_embedding", ligand_embedding),
                    **_stat("talpha/prot_ctx", prot_ctx),
                    **_stat("talpha/lig_ctx", lig_ctx),
                })
                self.latest_monitor["talpha/protein_update_ratio"] = float(
                    (torch.linalg.vector_norm(prot_ctx, dim=-1).mean() /
                     (torch.linalg.vector_norm(protein_tokens_before_attn, dim=-1).mean() + eps)).detach().cpu()
                )
                self.latest_monitor["talpha/ligand_update_ratio"] = float(
                    (torch.linalg.vector_norm(lig_ctx, dim=-1).mean() /
                     (torch.linalg.vector_norm(ligand_tokens_before_attn, dim=-1).mean() + eps)).detach().cpu()
                )
        else:
            self.latest_monitor = {}

        if return_aux:
            return out, emb
        return out, emb

class GatedFusion(nn.Module):
    def __init__(self, phys_dim=256, biattn_dim=1024, hidden_dim=256, dropout=0.3):
        super().__init__()

        self.proj_phys = nn.Sequential(
            nn.Linear(phys_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout)
        )

        self.proj_biattn = nn.Sequential(
            nn.Linear(biattn_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout)
        )

        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )

        self.out = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.BatchNorm1d(128),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, phys_feat, biattn_feat):
        h_phys = self.proj_phys(phys_feat)
        h_biattn = self.proj_biattn(biattn_feat)

        combined = torch.cat([h_phys, h_biattn], dim=1)
        gate = self.gate_net(combined)

        fused_feat = gate * h_phys + (1.0 - gate) * h_biattn
        delta_phys_ind = self.out(gate * h_phys)
        delta_biattn_ind = self.out((1.0 - gate) * h_biattn)

        self.last_gate_stats = {
            'gate_mean': gate.mean().item(),
            'gate_std': gate.std(unbiased=False).item(),
            'gate_min': gate.min().item(),
            'gate_max': gate.max().item(),
            'gate_p10': torch.quantile(gate.detach().float().reshape(-1), 0.10).item(),
            'gate_p50': torch.quantile(gate.detach().float().reshape(-1), 0.50).item(),
            'gate_p90': torch.quantile(gate.detach().float().reshape(-1), 0.90).item(),
            'gate_phys_mean': gate.mean().item(),
            'gate_biattn_mean': (1.0 - gate).mean().item(),
            'h_phys_norm_mean': h_phys.norm(dim=1).mean().item(),
            'h_biattn_norm_mean': h_biattn.norm(dim=1).mean().item(),
            'fused_feat_norm_mean': fused_feat.norm(dim=1).mean().item(),
            'delta_phys_ind': delta_phys_ind.mean().item(),
            'delta_biattn_ind': delta_biattn_ind.mean().item(),
        }

        return self.out(fused_feat)

# # # part of EHIGN_PLA
class DTIPredictor(nn.Module):
    def __init__(self, node_feat_size, edge_feat_size, hidden_feat_size, config, device, metadata, mfe_checkpoint=None,layer_num=3):
        super(DTIPredictor, self).__init__()
        self.latest_monitor = {}
        # =================================================
        # Part A: MFE (语义/全局特征)
        # =================================================
        # 直接实例化你还原好的 LBAPredictor
        self.mfe_predictor = TAlphaPathwaysPredictor(config, device)
        # 🛠️ [核心修改] 加载预训练权重
        if mfe_checkpoint is not None and os.path.exists(mfe_checkpoint):
            print(f"🔄 Loading MFE pretrained model from: {mfe_checkpoint}")
            
            # 1. 读取 .pt 文件
            # map_location 确保权重被加载到当前设备 (CPU/GPU)
            pretrained_dict = torch.load(mfe_checkpoint, map_location=device)
            
            # 2. 这里的 pretrained_dict 可能是完整的 state_dict，也可能包含 optimizer 等信息
            # 如果你保存时是 torch.save(model.state_dict(), ...)，直接用即可
            # 如果你保存的是整个 checkpoint，可能需要取 ['state_dict']
            if 'state_dict' in pretrained_dict:
                pretrained_dict = pretrained_dict['state_dict']

            # 3. 加载权重到 mfe_predictor
            # strict=False 防止因为一些细微的命名差异报错 (比如 module. 前缀)
            # 但最好是用 strict=True 确保完美匹配
            try:
                self.mfe_predictor.load_state_dict(pretrained_dict, strict=True)
                print("✅ MFE weights loaded successfully!")
            except RuntimeError as e:
                print(f"⚠️ Strict loading failed, trying strict=False. Error: {e}")
                try:
                    self.mfe_predictor.load_state_dict(pretrained_dict, strict=False)
                except RuntimeError as e2:
                    # Handle size mismatches by filtering incompatible keys.
                    current = self.mfe_predictor.state_dict()
                    filtered = {}
                    skipped = 0
                    for k, v in pretrained_dict.items():
                        if k in current and hasattr(v, "shape") and hasattr(current[k], "shape") and v.shape == current[k].shape:
                            filtered[k] = v
                        else:
                            skipped += 1
                    missing, unexpected = self.mfe_predictor.load_state_dict(filtered, strict=False)
                    print(
                        f"⚠️ Non-strict loading still failed due to size mismatch: {e2}. "
                        f"Loaded {len(filtered)} keys, skipped {skipped}. "
                        f"Missing={len(missing)} Unexpected={len(unexpected)}"
                    )

            # 4. [强烈建议] 冻结 MFE 参数
            #既然是加载好的模型，前期不要让它动，防止被随机初始化的融合层带偏
            # print("❄️ Freezing MFE parameters...")
            # for param in self.mfe_predictor.parameters():
            #     param.requires_grad = False
        else:
            print("⚠️ No MFE checkpoint provided. Initializing MFE from scratch (Random weights).")
        # 计算 MFE 的特征维度 (你需要根据你的 LBAPredictor 实际情况确认)
        # 假设: Ligand(16) + Hetero(32/64) + Prot(128*3 或 128*2)
        # 只要代码跑起来不报错，这里填个大概，后面用 lazy linear 自动适配最好
        self.mfe_dim_estimate = 512

        # =================================================
        # Part B: EHIGN (物理/几何特征)
        # =================================================
        # 这一部分是你原来的 EHIGN 代码，保持原汁原味
        self.convs = nn.ModuleList()

        for _ in range(layer_num):
            convl = CIGConv(hidden_feat_size, hidden_feat_size)
            convp = CIGConv(hidden_feat_size, hidden_feat_size)
            convlp = NIGConv(hidden_feat_size, hidden_feat_size, feat_drop=0.1)
            convpl = NIGConv(hidden_feat_size, hidden_feat_size, feat_drop=0.1)
            conv = HeteroGraphConv(
                    {
                        'intra_l' : convl,
                        'intra_p' : convp,
                        'inter_l2p' : convlp,
                        'inter_p2l': convpl
                    }
                )
            self.convs.append(conv)

        self.lin_node_l = nn.Linear(node_feat_size, hidden_feat_size)
        self.lin_node_p = nn.Linear(node_feat_size, hidden_feat_size)
        self.lin_edge_ll = nn.Linear(edge_feat_size, hidden_feat_size)
        self.lin_edge_pp = nn.Linear(edge_feat_size, hidden_feat_size)

        self.lin_edge_lp = nn.Linear(11, hidden_feat_size)
        self.lin_edge_pl = nn.Linear(11, hidden_feat_size)

        # atom-atom affinities
        self.inter_atompairs = AtomAtomAffinities(hidden_feat_size, hidden_feat_size, hidden_feat_size)

        # bias correction
        self.bias_ligandpocket = BiasCorrectionLigandPocket(hidden_feat_size, hidden_feat_size, hidden_feat_size)
        self.bias_pocketligand = BiasCorrectionPocketLigand(hidden_feat_size, hidden_feat_size, hidden_feat_size)
        
        # =================================================
        # Part C: 后端融合层 (Late Fusion)
        # =================================================
        # 输入维度 = MFE特征 + EHIGN特征(128)
        # 我们使用 LazyLinear，让 PyTorch 在第一次运行时自动推断输入维度，
        # 这样你就不用担心算错 MFE 到底是 432 还是 320 了
        # 假设输入维度是 mfe_dim + 128
        # input_dim = 688

        # self.fusion_mlp = nn.Sequential(
        #     nn.Linear(input_dim, 256),
        #     nn.BatchNorm1d(256),    # 🟢 新增：BN层，防止两边特征分布差异过大
        #     nn.ReLU(),
        #     nn.Dropout(0.3),       
            
        #     nn.Linear(256, 128),
        #     nn.BatchNorm1d(128),    # 🟢 新增
        #     nn.ReLU(),
        #     nn.Dropout(0.3),        
            
        #     nn.Linear(128, 1)
        # )
        # 注意：你需要知道 ehign_dim 和 mfe_dim 分别是多少，而不是总和 input_dim
        
        mfe_dim = 512
        self.gate_fusion = GatedFusion(phys_dim=hidden_feat_size, biattn_dim=mfe_dim)

    def forward(self, bg):
        if (
            os.environ.get("FUSION_DEBUG_DP_DEVICE", "").strip().lower() in {"1", "true", "yes", "y", "on"}
            or os.environ.get("FUSION_DEBUG_DDP_DEVICE", "").strip().lower() in {"1", "true", "yes", "y", "on"}
        ):
            try:
                cur = torch.cuda.current_device() if torch.cuda.is_available() else -1
            except Exception:
                cur = -1
            g0 = bg[0]
            g4 = bg[4]
            g5 = bg[5]
            g6 = bg[6]
            g5_dev = getattr(getattr(g5, "x", None), "device", None)
            if g5_dev is None:
                g5_dev = getattr(getattr(g5, "node_coords", None), "device", None)
            dgl_node_dev = None
            try:
                dgl_node_dev = next(iter(g6.ndata["h"].values())).device
            except Exception:
                pass
            print(
                "[DEVICE_DEBUG] current_device=", cur,
                "rank=", os.environ.get("RANK", "0"),
                "local_rank=", os.environ.get("LOCAL_RANK", "0"),
                "lig_x=", g0.x.device,
                "surf=", g4.surface_coords.device,
                "prot_graph=", g5_dev,
                "dgl_node=", dgl_node_dev,
                "y_shape=", tuple(g0.y.shape),
                flush=True,
            )

        # -------------------------------------------
        # 1. 运行 MFE 分支
        # -------------------------------------------
        # 拿到预测值(pred_mfe)和双向注意力语义特征向量(emb_mfe)
        # dMaSIF (KeOps) 在混合精度下会报错，必须暂时关掉 autocast
        with torch.cuda.amp.autocast(enabled=False):
            # 将输入数据中的 float16 tensor, 转回 float32 等
            pred_mfe, emb_mfe = self.mfe_predictor(bg, return_aux=True)
            
            # [重要] 确保输出是 float32，防止影响后续计算
            if emb_mfe.dtype != torch.float32:
                emb_mfe = emb_mfe.float()

        # -------------------------------------------
        # 2. 运行 EHIGN 分支
        # -------------------------------------------
        bg1 = bg[6]
        atom_feats = bg1.ndata['h']
        bond_feats = bg1.edata['e']
        atom_feats = {
            'ligand':self.lin_node_l(atom_feats['ligand']),
            'pocket':self.lin_node_p(atom_feats['pocket'])
        }
        bond_feats = {
            ('ligand', 'intra_l', 'ligand'):self.lin_edge_ll(bond_feats[('ligand', 'intra_l', 'ligand')]),
            ('pocket', 'intra_p', 'pocket'):self.lin_edge_pp(bond_feats[('pocket', 'intra_p', 'pocket')]),       
            ('ligand', 'inter_l2p', 'pocket'):self.lin_edge_lp(bond_feats[('ligand', 'inter_l2p', 'pocket')]),    
            ('pocket', 'inter_p2l', 'ligand'):self.lin_edge_pl(bond_feats[('pocket', 'inter_p2l', 'ligand')]),        
        }

        bg1.edata['e'] = bond_feats

        rsts = atom_feats
        for conv in self.convs:
            rsts = conv(bg1, rsts)

        bg1.nodes['ligand'].data['h'] = rsts['ligand']
        bg1.nodes['pocket'].data['h'] = rsts['pocket']
        
        # 提取 EHIGN 全局特征 (对节点取平均)
        ehign_l = dgl.mean_nodes(bg1, 'h', ntype='ligand')
        ehign_p = dgl.mean_nodes(bg1, 'h', ntype='pocket')
        # 定义 ehign_global (这里取平均，也可以尝试拼接)
        ehign_global = (ehign_l + ehign_p) / 2
        # ===============================================

        # atom-atom affinities
        atompairs_lp, atompairs_pl = self.inter_atompairs(bg1)

        # bias correction
        bias_lp = self.bias_ligandpocket(bg1)
        bias_pl = self.bias_pocketligand(bg1)
        
        # 计算pred
        pred_lp = (atompairs_lp - bias_lp).view(-1)
        pred_pl = (atompairs_pl - bias_pl).view(-1)
        base_prediction = (pred_lp + pred_pl) / 2
        
        # -------------------------------------------
        # 4. 最终融合 (Gate: Physical + Bidirectional-Attention Semantic)
        # -------------------------------------------

        delta_gate = self.gate_fusion(ehign_global, emb_mfe).view(-1)

        # # esm_correction = self.esm_correction_layer(esm_global).view(-1)
        
        # 最终打分 = EHIGN(物理) Base + 门控融合项(含MFE和dMaSIF) + ESM修正
        final_aff = base_prediction + delta_gate

        enable_monitor = os.environ.get("FUSION_ENABLE_MONITOR", "").strip().lower() in {"1","true","yes","y","on"}
        if enable_monitor:
            with torch.no_grad():
                eps = 1e-8
                base_abs = base_prediction.abs().mean()
                gate_abs = delta_gate.abs().mean()
                esm_abs = torch.tensor(0.0, device=base_abs.device)
                total_abs = base_abs + gate_abs + eps

                gate_stats = getattr(self.gate_fusion, 'last_gate_stats', {})
                self.latest_monitor = {
                    'base_mean_abs': float(base_abs.detach().cpu()),
                    'base_abs_max': float(base_prediction.abs().max().detach().cpu()),
                    'geo_mean_abs': float(gate_abs.detach().cpu()),
                    'esm_mean_abs': float(esm_abs.detach().cpu()),
                    'geo_ratio': float((gate_abs / total_abs).detach().cpu()),
                    'esm_ratio': float((esm_abs / total_abs).detach().cpu()),
                    'base_ratio': float((base_abs / total_abs).detach().cpu()),
                    'ehign_norm': float(ehign_global.norm(dim=1).mean().detach().cpu()),
                    'ehign_global_norm_mean': float(ehign_global.norm(dim=1).mean().detach().cpu()),
                    'ehign_global_norm_std': float(ehign_global.norm(dim=1).std(unbiased=False).detach().cpu()) if ehign_global.size(0) > 1 else 0.0,
                    'ehign_global_abs_max': float(ehign_global.abs().max().detach().cpu()),
                    'h_l_norm_mean': float(ehign_l.norm(dim=1).mean().detach().cpu()),
                    'h_p_norm_mean': float(ehign_p.norm(dim=1).mean().detach().cpu()),
                    'emb_mfe_norm': float(emb_mfe.norm(dim=1).mean().detach().cpu()),
                    'emb_mfe_norm_mean': float(emb_mfe.norm(dim=1).mean().detach().cpu()),
                    'emb_mfe_norm_std': float(emb_mfe.norm(dim=1).std(unbiased=False).detach().cpu()) if emb_mfe.size(0) > 1 else 0.0,
                    'emb_mfe_abs_mean': float(emb_mfe.abs().mean().detach().cpu()),
                    'emb_mfe_abs_max': float(emb_mfe.abs().max().detach().cpu()),
                    'pred_lp_abs_mean': float(pred_lp.abs().mean().detach().cpu()),
                    'pred_pl_abs_mean': float(pred_pl.abs().mean().detach().cpu()),
                    'lp_pl_gap_mean': float((pred_lp - pred_pl).abs().mean().detach().cpu()),
                    'lp_pl_gap_max': float((pred_lp - pred_pl).abs().max().detach().cpu()),
                    'delta_gate_mean': float(delta_gate.mean().detach().cpu()),
                    'delta_gate_std': float(delta_gate.std(unbiased=False).detach().cpu()) if delta_gate.numel() > 1 else 0.0,
                    'delta_gate_min': float(delta_gate.min().detach().cpu()),
                    'delta_gate_max': float(delta_gate.max().detach().cpu()),
                    'delta_gate_abs_mean': float(delta_gate.abs().mean().detach().cpu()),
                    'delta_gate_abs_max': float(delta_gate.abs().max().detach().cpu()),
                    'delta_vs_base_corr_batch': _corr(delta_gate, base_prediction),
                    'esm_corr_mean': 0.0,
                }
                self.latest_monitor.update(_stat("pred_mfe", pred_mfe))
                # gate_stats are already python floats
                self.latest_monitor.update({k: float(v) for k, v in gate_stats.items() if isinstance(v, (int, float))})
                talpha_monitor = getattr(self.mfe_predictor, "latest_monitor", {})
                if isinstance(talpha_monitor, dict):
                    self.latest_monitor.update({k: float(v) for k, v in talpha_monitor.items() if isinstance(v, (int, float))})
        else:
            self.latest_monitor = {}
        # 返回: 物理辅助预测1, 物理辅助预测2, 最终融合预测
        return pred_lp, pred_pl, final_aff
        # return (atompairs_lp - bias_lp).view(-1), (atompairs_pl - bias_pl).view(-1)

class AtomAtomAffinities(nn.Module):
    def __init__(self, node_feat_size, edge_feat_size, hidden_feat_size):
        super(AtomAtomAffinities, self).__init__()
        self.prj_lp_src = nn.Linear(node_feat_size, hidden_feat_size)
        self.prj_lp_dst = nn.Linear(node_feat_size, hidden_feat_size)
        self.prj_lp_edge = nn.Linear(edge_feat_size, hidden_feat_size)

        self.prj_pl_src = nn.Linear(node_feat_size, hidden_feat_size)
        self.prj_pl_dst = nn.Linear(node_feat_size, hidden_feat_size)
        self.prj_pl_edge = nn.Linear(edge_feat_size, hidden_feat_size)

        self.fc_lp = nn.Linear(hidden_feat_size, 1)
        self.fc_pl = nn.Linear(hidden_feat_size, 1)

    def apply_interactions(self, edges):
        return {'i' : edges.data['e'] * edges.src['h'] * edges.dst['h']}

    def forward(self, g):
        with g.local_scope():
            node_ligand_feats = g.nodes['ligand'].data['h']
            node_pocket_feats = g.nodes['pocket'].data['h']
            edge_lp_feat = g.edges['inter_l2p'].data['e']
            edge_pl_feat = g.edges['inter_p2l'].data['e']

            g.nodes['ligand'].data['h'] = self.prj_lp_src(node_ligand_feats)
            g.nodes['pocket'].data['h'] = self.prj_lp_dst(node_pocket_feats)
            g.edges['inter_l2p'].data['e'] = self.prj_lp_edge(edge_lp_feat)
            g.apply_edges(self.apply_interactions, etype='inter_l2p')
            logit_lp = self.fc_lp(g.edges['inter_l2p'].data['i'])
            g.edges['inter_l2p'].data['logit_lp'] = logit_lp
            logit_lp = dgl.sum_edges(g, 'logit_lp', etype='inter_l2p')

            g.nodes['ligand'].data['h'] = self.prj_pl_src(node_ligand_feats)
            g.nodes['pocket'].data['h'] = self.prj_pl_dst(node_pocket_feats)
            g.edges['inter_p2l'].data['e'] = self.prj_pl_edge(edge_pl_feat)
            g.apply_edges(self.apply_interactions, etype='inter_p2l')
            logit_pl = self.fc_pl(g.edges['inter_p2l'].data['i'])
            g.edges['inter_p2l'].data['logit_pl'] = logit_pl
            logit_pl = dgl.sum_edges(g, 'logit_pl', etype='inter_p2l')

            return logit_lp, logit_pl

class BiasCorrectionLigandPocket(nn.Module):
    def __init__(self, node_feat_size, edge_feat_size, hidden_feat_size):
        super(BiasCorrectionLigandPocket, self).__init__()
        self.prj_src = nn.Linear(node_feat_size, hidden_feat_size)
        self.prj_dst = nn.Linear(node_feat_size, hidden_feat_size)
        self.prj_edge = nn.Linear(edge_feat_size, hidden_feat_size)

        self.w_src = nn.Linear(node_feat_size, hidden_feat_size)
        self.w_dst = nn.Linear(node_feat_size, hidden_feat_size)
        self.w_edge = nn.Linear(edge_feat_size, hidden_feat_size)

        self.lin_att = nn.Sequential(
            nn.PReLU(),
            nn.Linear(hidden_feat_size, 1)
        )

        self.fc = FC(hidden_feat_size, 200, 2, 0.1, 1)

    def get_weight(self, edges):
        w = edges.src['h'] + edges.dst['h'] + edges.data['e']
        w = self.lin_att(w)

        return {'w' : w}
    
    def apply_scores(self, edges):
        return {'l' : edges.data['a'] * edges.data['e'] * edges.src['h'] * edges.dst['h']}

    def forward(self, g):
        with g.local_scope():
            node_ligand_feats = g.nodes['ligand'].data['h']
            node_pocket_feats = g.nodes['pocket'].data['h']
            edge_feat = g.edges['inter_l2p'].data['e']

            g.nodes['ligand'].data['h'] = self.prj_src(node_ligand_feats)
            g.nodes['pocket'].data['h'] = self.prj_dst(node_pocket_feats)
            g.edges['inter_l2p'].data['e'] = self.prj_edge(edge_feat)
            g.apply_edges(self.get_weight, etype='inter_l2p')
            scores = edge_softmax(g['inter_l2p'], g.edges['inter_l2p'].data['w'])

            g.edges['inter_l2p'].data['a'] = scores
            g.nodes['ligand'].data['h'] = self.w_src(node_ligand_feats)
            g.nodes['pocket'].data['h'] = self.w_dst(node_pocket_feats)
            g.edges['inter_l2p'].data['e'] = self.w_edge(edge_feat)
            g.apply_edges(self.apply_scores, etype='inter_l2p')

            bias = self.fc(dgl.sum_edges(g, 'l', etype='inter_l2p')) 
            
            return bias

class BiasCorrectionPocketLigand(nn.Module):
    def __init__(self, node_feat_size, edge_feat_size, hidden_feat_size):
        super(BiasCorrectionPocketLigand, self).__init__()
        self.prj_src = nn.Linear(node_feat_size, hidden_feat_size)
        self.prj_dst = nn.Linear(node_feat_size, hidden_feat_size)
        self.prj_edge = nn.Linear(edge_feat_size, hidden_feat_size)

        self.w_src = nn.Linear(node_feat_size, hidden_feat_size)
        self.w_dst = nn.Linear(node_feat_size, hidden_feat_size)
        self.w_edge = nn.Linear(edge_feat_size, hidden_feat_size)

        self.lin_att = nn.Sequential(
            nn.PReLU(),
            nn.Linear(hidden_feat_size, 1)
        )

        self.fc = FC(hidden_feat_size, 200, 2, 0.1, 1)

    def get_weight(self, edges):
        w = edges.src['h'] + edges.dst['h'] + edges.data['e']
        w = self.lin_att(w)

        return {'w' : w}
    
    def apply_scores(self, edges):
        return {'l' : edges.data['a'] * edges.data['e'] * edges.src['h'] * edges.dst['h']}

    def forward(self, g):
        with g.local_scope():
            node_ligand_feats = g.nodes['ligand'].data['h']
            node_pocket_feats = g.nodes['pocket'].data['h']
            edge_feat = g.edges['inter_p2l'].data['e']

            g.nodes['ligand'].data['h'] = self.prj_src(node_ligand_feats)
            g.nodes['pocket'].data['h'] = self.prj_dst(node_pocket_feats)
            g.edges['inter_p2l'].data['e'] = self.prj_edge(edge_feat)
            g.apply_edges(self.get_weight, etype='inter_p2l')
            scores = edge_softmax(g['inter_p2l'], g.edges['inter_p2l'].data['w'])

            g.edges['inter_p2l'].data['a'] = scores
            g.nodes['ligand'].data['h'] = self.w_src(node_ligand_feats)
            g.nodes['pocket'].data['h'] = self.w_dst(node_pocket_feats)
            g.edges['inter_p2l'].data['e'] = self.w_edge(edge_feat)
            g.apply_edges(self.apply_scores, etype='inter_p2l')

            bias = self.fc(dgl.sum_edges(g, 'l', etype='inter_p2l')) 
            
            return bias

class FC(nn.Module):
    def __init__(self, d_graph_layer, d_FC_layer, n_FC_layer, dropout, n_tasks):
        super(FC, self).__init__()
        self.d_graph_layer = d_graph_layer
        self.d_FC_layer = d_FC_layer
        self.n_FC_layer = n_FC_layer
        self.dropout = dropout
        self.predict = nn.ModuleList()
        for j in range(self.n_FC_layer):
            if j == 0:
                self.predict.append(nn.Linear(self.d_graph_layer, self.d_FC_layer))
                self.predict.append(nn.Dropout(self.dropout))
                self.predict.append(nn.LeakyReLU())
                self.predict.append(nn.BatchNorm1d(d_FC_layer))
            if j == self.n_FC_layer - 1:
                self.predict.append(nn.Linear(self.d_FC_layer, n_tasks))
            else:
                self.predict.append(nn.Linear(self.d_FC_layer, self.d_FC_layer))
                self.predict.append(nn.Dropout(self.dropout))
                self.predict.append(nn.LeakyReLU())
                self.predict.append(nn.BatchNorm1d(d_FC_layer))

    def forward(self, h):
        for layer in self.predict:
            h = layer(h)

        return h
