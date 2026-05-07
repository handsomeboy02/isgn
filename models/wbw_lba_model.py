import math
import torch
import torch.nn as nn
from torch_geometric.nn import AttentiveFP
from models.pl_model import HeteroGNN
from models.protein_multimodal import ProteinMultimodalNetwork
import torch.nn as nn
from dgl.nn.pytorch import edge_softmax
import dgl
from CIGConv import CIGConv
from NIGConv import NIGConv
from HGC import HeteroGraphConv
import torch.nn.functional as F
import numpy as np
import os
from wbw import *

class LBAPredictor(torch.nn.Module):
    def __init__(self, metadata, config, device):
        super().__init__()
        self.heterognn = HeteroGNN(metadata, edge_dim=10, hidden_channels=64, out_channels=8,num_layers=3)
        self.ligandgnn = AttentiveFP(in_channels=18,hidden_channels=64,out_channels=16,edge_dim=12,num_timesteps=3,num_layers=3,dropout=0.3)
        self.pmn =  ProteinMultimodalNetwork(config, device)

        self.out = nn.Sequential(
            nn.Linear(16+32+128+128+128, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.ReLU()
        )
        
    def forward(self, data, return_aux=False):
        g_l = data[0]
        g_pl = data[1]
        pro_seq = data[2]
        ligand_center = data[3]
        protein = data[4] # the axis of protein
        protein_graph = data[5]

        l = self.ligandgnn(x=g_l.x,edge_index=g_l.edge_index,edge_attr=g_l.edge_attr,batch=g_l.batch)
        complex = self.heterognn(g_pl.x_dict, g_pl.edge_index_dict, g_pl.edge_attr_dict, g_pl.batch_dict)
        
        if return_aux:
            prot, p_sur_new = self.pmn(pro_seq, protein, protein_graph, ligand_center, return_aux=True)
        else:
            prot = self.pmn(pro_seq, protein, protein_graph, ligand_center)

        emb = torch.cat((l,complex,prot),dim=1)
        out = self.out(emb)
        if return_aux:
            return torch.squeeze(out), emb, p_sur_new
        return torch.squeeze(out), emb

class TriGatedFusion(nn.Module):
    def __init__(self, phys_dim=128, mfe_dim=432, dmasif_dim=128, hidden_dim=256, dropout=0.3):
        super().__init__()
        
        # 1. 各自分支的投影层
        self.proj_phys = nn.Sequential(
            nn.Linear(phys_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout)
        )
        
        self.proj_mfe = nn.Sequential(
            nn.Linear(mfe_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout)
        )
        
        self.proj_dmasif = nn.Sequential(
            nn.Linear(dmasif_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout)
        )
        
        # 2. 门控网络：输入三个拼接的特征（物理特征在这里仅作为判断上下文）
        # 改为多维门控 (Channel-wise)，输出 hidden_dim * 2 (给 MFE 和 dMaSIF 各一个 hidden_dim 维度的 gate)
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2),
            nn.Sigmoid()
        )
        
        # 3. 最终预测层 (输出结合增量)
        self.out = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.BatchNorm1d(128),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )
        
        # [修改]：去除0初始化，让网络自然竞争，恢复跑出最高分状态的参数配置
        # last_layer = self.out[-1]
        # # nn.init.constant_(last_layer.weight, 0.0)
        # # nn.init.constant_(last_layer.bias, 0.0)

    def forward(self, phys_feat, mfe_feat, dmasif_feat):
        # 1. 投影到相同空间
        h_phys = self.proj_phys(phys_feat)
        h_mfe = self.proj_mfe(mfe_feat)
        h_dmasif = self.proj_dmasif(dmasif_feat)
        
        # 2. 计算门控 (物理只作为 Context，帮网络判断该用哪些修正特征)
        combined = torch.cat([h_phys, h_mfe, h_dmasif], dim=1)
        gates = self.gate_net(combined) # [Batch, hidden_dim * 2]
        
        # 💡 取出修正特征（MFE 和 dMaSIF）的"通道特征级"(Channel-wise)的独立权重
        gate_mfe = gates[:, 0].unsqueeze(1)
        gate_dmasif = gates[:, 1].unsqueeze(1)
        
        # 监控各支修正增量
        delta_mfe_ind = self.out(gate_mfe * h_mfe)
        delta_dmasif_ind = self.out(gate_dmasif * h_dmasif)

        self.last_gate_stats = {
            'gate_phys_mean': 0.0, # 物理已经作为 base，不重复贡献，仅作上下文
            'gate_mfe_mean': gate_mfe.mean().item(),
            'gate_dmasif_mean': gate_dmasif.mean().item(),
            'delta_phys_ind': 0.0,
            'delta_mfe_ind': delta_mfe_ind.mean().item(),
            'delta_dmasif_ind': delta_dmasif_ind.mean().item()
        }
        
        # 3. 加权融合表征 (特征层面的软选择：只融合 MFE 和 dMaSIF)
        fused_feat = gate_mfe * h_mfe + gate_dmasif * h_dmasif
        
        # 4. 输出残差网络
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
        self.mfe_predictor = LBAPredictor(metadata, config, device)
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
                self.mfe_predictor.load_state_dict(pretrained_dict, strict=False)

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
        self.mfe_dim_estimate = 400 # 估算值，后面会自动调整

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
        
        mfe_dim = 432
        dmasif_dim = 128
        
        # 新的三路门控融合：MFE总体特征, EHIGN物理特征, 深度dMaSIF特征
        self.tri_gate_fusion = TriGatedFusion(phys_dim=hidden_feat_size, mfe_dim=mfe_dim, dmasif_dim=dmasif_dim)

    def forward(self, bg):
        ligand_center = bg[3]
        protein = bg[4]
        # -------------------------------------------
        # 1. 运行 MFE 分支
        # -------------------------------------------
        # 拿到预测值(pred_mfe)和特征向量(emb_mfe)以及经过 Transformer 的深入 dmasif特征(p_sur_new)
        # dMaSIF (KeOps) 在混合精度下会报错，必须暂时关掉 autocast
        with torch.cuda.amp.autocast(enabled=False):
            # 将输入数据中的 float16 tensor, 转回 float32 等
            pred_mfe, emb_mfe, p_sur_new = self.mfe_predictor(bg, return_aux=True)
            
            # [重要] 确保输出是 float32，防止影响后续计算
            if emb_mfe.dtype != torch.float32:
                emb_mfe = emb_mfe.float()
            if p_sur_new.dtype != torch.float32:
                p_sur_new = p_sur_new.float()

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
        # 4. 最终融合 (Tri-Gate: Physical, MFE Global, Deep dMaSIF)
        # -------------------------------------------
        
        # 计算三路融合的增量
        delta_tri = self.tri_gate_fusion(ehign_global, emb_mfe, p_sur_new).view(-1)

        # # esm_correction = self.esm_correction_layer(esm_global).view(-1)
        
        # 最终打分 = EHIGN(物理) Base + 门控融合项(含MFE和dMaSIF) + ESM修正
        final_aff = base_prediction + delta_tri # 已移除 esm_correction，避免走序列捷径过拟合

        with torch.no_grad():
            eps = 1e-8
            base_abs = base_prediction.abs().mean()
            tri_abs = delta_tri.abs().mean()
            esm_abs = torch.tensor(0.0) # esm_correction.abs().mean()
            total_abs = base_abs + tri_abs + eps

            gate_stats = getattr(self.tri_gate_fusion, 'last_gate_stats', {})
            self.latest_monitor = {
                'base_mean_abs': base_abs.item(),
                'geo_mean_abs': tri_abs.item(), # 保留字段名以免外部报错
                'esm_mean_abs': esm_abs.item(),
                'geo_ratio': (tri_abs / total_abs).item(),
                'esm_ratio': (esm_abs / total_abs).item(),
                'base_ratio': (base_abs / total_abs).item(),
                'p_sur_norm': p_sur_new.norm(dim=1).mean().item(),
                'ehign_norm': ehign_global.norm(dim=1).mean().item(),
                'emb_mfe_norm': emb_mfe.norm(dim=1).mean().item(),
                'delta_tri_mean': delta_tri.mean().item(),
                'esm_corr_mean': 0.0, # esm_correction.mean().item(),
            }
            self.latest_monitor.update(gate_stats)

        # 🟢 【新增】打印调试信息 (每隔几次打印一次，防止刷屏)
        # 只要看 tensor 的 .item() 就能知道具体数值
        if self.training and torch.rand(1).item() < 0.01: # 约 1% 的概率打印
            print("\n--- Tri-Gate Monitor ---")
            print(f"Base Pred Mean: {base_prediction.mean().item():.4f}")
            print(f"Tri-Gate Corr:  {delta_tri.mean().item():.4f}")
            
            if 'gate_phys_mean' in self.latest_monitor:
                print(f"✅ Gate Weights  -> Phys: {self.latest_monitor['gate_phys_mean']:.3f}, "
                      f"MFE: {self.latest_monitor['gate_mfe_mean']:.3f}, "
                      f"dMaSIF: {self.latest_monitor['gate_dmasif_mean']:.3f}")
                print(f"📊 Branch output -> Phys_Δ: {self.latest_monitor['delta_phys_ind']:.3f}, "
                      f"MFE_Δ: {self.latest_monitor['delta_mfe_ind']:.3f}, "
                      f"dMaSIF_Δ: {self.latest_monitor['delta_dmasif_ind']:.3f}")
                print(f"🔍 ESM Corr    -> {self.latest_monitor['esm_corr_mean']:.3f}")
            print("--------------------------\n")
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