import torch
import torch.nn as nn
from dmasif_encoder.protein_surface_encoder import dMaSIF
from dmasif_encoder.data_iteration import process
from torch_geometric.utils import to_dense_batch

class StandaloneSurfaceEncoder(nn.Module):
    def __init__(self, config, feature_dim=64, output_dim=256):
        super().__init__()
        # 1. 纯净的底层 dMaSIF
        self.dmasif = dMaSIF(config.model.dmasif)
        
        # 2. 智能注意力池化 (替代 Transformer)
        self.attn_scorer = nn.Sequential(
            nn.LazyLinear(128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )
        
        # 3. 维度对齐层
        self.projector = nn.Sequential(
            nn.LazyLinear(output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ELU(),
            nn.Dropout(0.3)
        )

    def forward(self, ligand_center, protein):
        # 提取点云特征 [Batch, 512, 64]
        P_processed = process(protein, ligand_center, self.dmasif)
        outputs = self.dmasif(P_processed)
        surface_emb, mask = to_dense_batch(outputs["embedding"], outputs["batch"])
        
        # 注意力加权浓缩
        attn_scores = self.attn_scorer(surface_emb)
        mask_bool = mask.unsqueeze(-1)
        attn_scores = attn_scores.masked_fill(~mask_bool, float('-inf'))
        attn_weights = torch.softmax(attn_scores, dim=1)
        
        # [Batch, 64] -> [Batch, 256] 的几何特征 (F_geo)
        global_surface_feat = torch.sum(surface_emb * attn_weights, dim=1)
        return self.projector(global_surface_feat)


class PhysGeoGatedFusion(nn.Module):
    def __init__(self, phys_dim=128, geo_dim=256, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.proj_phys = nn.Sequential(
            nn.Linear(phys_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU()
        )
        self.proj_geo = nn.Sequential(
            nn.Linear(geo_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU()
        )
        
        # 门控网络：输入物理和几何的拼接，输出 0~1 的权重
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid() 
        )
        
        # 最终输出修正分 \Delta S_geo
        self.out_mlp = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

        # 训练可观测性缓存（供外部 trainer 读取）
        self.last_gate_stats = {}

    def forward(self, f_phys, f_geo):
        h_phys = self.proj_phys(f_phys)
        h_geo = self.proj_geo(f_geo)
        
        # 门控裁决
        gate_weight = self.gate(torch.cat([h_phys, h_geo], dim=-1))

        with torch.no_grad():
            gate_detached = gate_weight.detach().float()
            self.last_gate_stats = {
                'gate_mean': gate_detached.mean().item(),
                'gate_std': gate_detached.std(unbiased=False).item(),
                'gate_p10': torch.quantile(gate_detached, 0.10).item(),
                'gate_p50': torch.quantile(gate_detached, 0.50).item(),
                'gate_p90': torch.quantile(gate_detached, 0.90).item(),
            }
        
        # 加权融合：门控决定几何特征的占比
        fused_feat = gate_weight * h_geo + (1 - gate_weight) * h_phys
        
        return self.out_mlp(fused_feat)