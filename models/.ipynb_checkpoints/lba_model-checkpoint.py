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
        
    def forward(self, data):
        g_l = data[0]
        g_pl = data[1]
        pro_seq = data[2]
        ligand_center = data[3]
        protein = data[4] # the axis of protein
        protein_graph = data[5]

        l = self.ligandgnn(x=g_l.x,edge_index=g_l.edge_index,edge_attr=g_l.edge_attr,batch=g_l.batch)
        complex = self.heterognn(g_pl.x_dict, g_pl.edge_index_dict, g_pl.edge_attr_dict, g_pl.batch_dict)
        prot = self.pmn(pro_seq, protein, protein_graph,ligand_center)#ligand_center not used

        emb = torch.cat((l,complex,prot),dim=1)
        y_hat = self.out(emb)
        return torch.squeeze(y_hat)


# # # part of EHIGN_PLA features
class LBAFeature(torch.nn.Module):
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
        
    def forward(self, data):
        g_l = data[0]
        g_pl = data[1]
        pro_seq = data[2]
        ligand_center = data[3]
        protein = data[4]
        protein_graph = data[5]

        # l = self.ligandgnn(x=g_l.x,edge_index=g_l.edge_index,edge_attr=g_l.edge_attr,batch=g_l.batch)
        # complex = self.heterognn(g_pl.x_dict, g_pl.edge_index_dict, g_pl.edge_attr_dict, g_pl.batch_dict)
        prot = self.pmn(pro_seq, protein, protein_graph,ligand_center)
        # print("prot:",prot.size())
        # emb = torch.cat((l,complex,prot),dim=1)
        # y_hat = self.out(emb)
        return prot
    

# # # part of EHIGN_PLA
class DTIPredictor(nn.Module):
    def __init__(self, node_feat_size, edge_feat_size, hidden_feat_size, config, device, metadata, layer_num=3):
        super(DTIPredictor, self).__init__()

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
        self.inter_atompairs = AtomAtomAffinities(hidden_feat_size, hidden_feat_size, hidden_feat_size,config=config,device=device,metadata=metadata)

        # bias correction
        self.bias_ligandpocket = BiasCorrectionLigandPocket(hidden_feat_size, hidden_feat_size, hidden_feat_size)
        self.bias_pocketligand = BiasCorrectionPocketLigand(hidden_feat_size, hidden_feat_size, hidden_feat_size)
        self.config=config
        self.device=device
        self.metadata=metadata
        self.pmn = self.inter_atompairs.lba_feature_module.pmn # PTIPredictor.pmn in training process

        

    def forward(self, bg):
        # print(bg)
        bg1=bg[6]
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

        # atom-atom affinities
        bg[6]=bg1
        atompairs_lp, atompairs_pl, aff = self.inter_atompairs(bg)

        # bias correction
        bias_lp = self.bias_ligandpocket(bg1)
        bias_pl = self.bias_pocketligand(bg1)

        return (atompairs_lp - bias_lp).view(-1), (atompairs_pl - bias_pl).view(-1), aff.view(-1)

class AtomAtomAffinities(nn.Module):
    def __init__(self, node_feat_size, edge_feat_size, hidden_feat_size,  config, device, metadata):
        super(AtomAtomAffinities, self).__init__()
        self.prj_lp_src = nn.Linear(node_feat_size, hidden_feat_size)
        # self.prj_lp_dst = nn.Linear(node_feat_size+384, hidden_feat_size)## add surface features dim
        self.prj_lp_dst = nn.Linear(node_feat_size+256, hidden_feat_size)## add surface features dim #decrease from 384 to 256
        self.prj_lp_edge = nn.Linear(edge_feat_size, hidden_feat_size)

        self.prj_pl_src = nn.Linear(node_feat_size, hidden_feat_size)
        # self.prj_pl_dst = nn.Linear(node_feat_size+384, hidden_feat_size)## add surface features dim
        self.prj_pl_dst = nn.Linear(node_feat_size+256, hidden_feat_size)## add surface features dim #decrease from 384 to 256
        self.prj_pl_edge = nn.Linear(edge_feat_size, hidden_feat_size)

        self.fc_lp = nn.Linear(hidden_feat_size, 1)
        self.fc_pl = nn.Linear(hidden_feat_size, 1)
        self.config=config
        self.device=device
        self.metadata=metadata
        self.lba_feature_module = LBAFeature(self.metadata, self.config, self.device)
        self.out = nn.Sequential(
            # nn.Linear(hidden_feat_size+384, 256),
            # nn.Linear(hidden_feat_size+256, 256),# decrease hidden_feat_size from384 to 256
            
            # transformer decrease data dim  to 256
            # nn.ReLU(),
            # nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            # nn.ReLU(),
            nn.LeakyReLU(negative_slope=0.01),  #  LeakyReLU instead  ReLU
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Softplus() #replace Relu
            # nn.ReLU() #
        )
        

        # Transformer decoder to fuse graph_ligand_feats and lba_output
        self.transformer_decoder = nn.TransformerDecoderLayer(d_model=256, nhead=8, batch_first=True)
        
         # 线性层将 graph_ligand_feats 转换为与 lba_output 兼容的维度
        self.ligand_feat_proj = nn.Linear(hidden_feat_size, 256)
        

    def apply_interactions(self, edges):
        return {'i' : edges.data['e'] * edges.src['h'] * edges.dst['h']}

    def forward(self, g):
        
        g1=g[6]
        with g1.local_scope():
            node_ligand_feats = g1.nodes['ligand'].data['h']
            node_pocket_feats = g1.nodes['pocket'].data['h']
            edge_lp_feat = g1.edges['inter_l2p'].data['e']
            edge_pl_feat = g1.edges['inter_p2l'].data['e']
            # print("node_pocket_feats:",node_ligand_feats.size())
            
            # 获取 LBAFeature 的输出
            lba_output = self.lba_feature_module(g)
            # print("lba_output:",lba_output.size())
            
            # 获取 batch 索引
            batch_index = g1.batch_num_nodes('pocket')  # 获取每个子图的 pocket 节点数量
            batch_offsets = torch.cumsum(torch.cat([torch.tensor([0],device=self.device), batch_index[:-1].to(self.device)]), dim=0)
            
            # 将 lba_output 复制到每个节点
            expanded_lba_output = []
            for i, num_nodes in enumerate(batch_index):
                expanded_lba_output.append(lba_output[i].unsqueeze(0).expand(num_nodes, -1))
            expanded_lba_output = torch.cat(expanded_lba_output, dim=0)  # [num_total_nodes, 384]
            # print("expanded_lba_output:",expanded_lba_output.size())
            node_pocket_feats= torch.cat((node_pocket_feats, expanded_lba_output), dim=-1)
            
            g1.nodes['ligand'].data['h'] = self.prj_lp_src(node_ligand_feats)
            g1.nodes['pocket'].data['h'] = self.prj_lp_dst(node_pocket_feats)## add surface features
            g1.edges['inter_l2p'].data['e'] = self.prj_lp_edge(edge_lp_feat)
            g1.apply_edges(self.apply_interactions, etype='inter_l2p')
            
            logit_lp = self.fc_lp(g1.edges['inter_l2p'].data['i'])
            g1.edges['inter_l2p'].data['logit_lp'] = logit_lp
            logit_lp = dgl.sum_edges(g1, 'logit_lp', etype='inter_l2p')

            g1.nodes['ligand'].data['h'] = self.prj_pl_src(node_ligand_feats)
            g1.nodes['pocket'].data['h'] = self.prj_pl_dst(node_pocket_feats)## add surface features
            g1.edges['inter_p2l'].data['e'] = self.prj_pl_edge(edge_pl_feat)
            g1.apply_edges(self.apply_interactions, etype='inter_p2l')
            logit_pl = self.fc_pl(g1.edges['inter_p2l'].data['i'])
            g1.edges['inter_p2l'].data['logit_pl'] = logit_pl
            logit_pl = dgl.sum_edges(g1, 'logit_pl', etype='inter_p2l')
            
            # 池化节点特征
            graph_ligand_feats = dgl.mean_nodes(g1, 'h', ntype='ligand')
            # print("graph_ligand_feats:",graph_ligand_feats.size())
            # print("lba_output:",lba_output.size())
            # fused_feats = torch.cat([graph_ligand_feats, lba_output], dim=-1)#graph_ligand_feats:[batch,hidden_feat_size], lba_output:[batch,256]
            
            
            # 对 graph_ligand_feats 和 lba_output 进行维度扩展并输入 TransformerEncoder
            # 使用线性层将 graph_ligand_feats 投影到 256 维
            graph_ligand_feats_proj = self.ligand_feat_proj(graph_ligand_feats)  # [batch_size, 256]
            
            # 将 graph_ligand_feats 和 lba_output 维度扩展以适应 Transformer Decoder
            graph_ligand_feats_proj = graph_ligand_feats_proj.unsqueeze(1)  # [batch_size, 1, 256]
            lba_output = lba_output.unsqueeze(1)  # [batch_size, 1, 256]

            # 使用 Transformer Decoder 融合两种特征
            fused_feats = self.transformer_decoder(graph_ligand_feats_proj, lba_output)  # [batch_size, 1, 256]
            fused_feats = fused_feats.squeeze(1)  # [batch_size, 256]
            # print("fused_feats:",fused_feats.size())
            
            affinity = self.out(fused_feats)
            if torch.isnan(affinity).any():
                print("NaN found in affinity:", affinity)

            return logit_lp, logit_pl, affinity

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
