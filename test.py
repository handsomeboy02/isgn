import os
import torch
import warnings
from sklearn import metrics
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import torch.nn.functional as F
# from torch_geometric.data import DataLoader
from torch.utils.data import DataLoader # # from torch_geometric dataloader to torch dataloader
from sklearn.linear_model import LinearRegression
from easydict import EasyDict
import scipy
import yaml
from torch_geometric.data import Batch
import dgl
from models.lba_model import LBAPredictor,DTIPredictor
# from binding_data import PLBA_Dataset, Com_Dataset
from binding_data import Com_Dataset, collate_fn
from dmasif_encoder.data_iteration import iterate_surface_precompute
import pandas as pd
import wandb
import random
seed = 100
torch.manual_seed(seed)
random.seed(seed)
torch.cuda.manual_seed(seed)
device = torch.device('cuda')
def set_gpu(data, device):
    data_gpu = []
    for g in data:
        data_gpu.append(g.to(device))
    return data_gpu
def metrics_reg(targets,predicts):
    mae = metrics.mean_absolute_error(y_true=targets,y_pred=predicts)
    rmse = metrics.mean_squared_error(y_true=targets,y_pred=predicts,squared=False)
    r = scipy.stats.mstats.pearsonr(targets, predicts)[0]

    x = [ [item] for item in predicts]
    lr = LinearRegression()
    lr.fit(X=x,y=targets)
    y_ = lr.predict(x)
    sd = (((targets - y_) ** 2).sum() / (len(targets) - 1)) ** 0.5

    return [mae,rmse,r,sd]
def my_test_2019(test_loader, metadata, kf_filepath, config):
    p_affinity = []
    y_affinity = []

    if kf_filepath.endswith('.pt'):
        model_path = kf_filepath    
    else:
        model_path = os.path.join(kf_filepath, 'best_model.pt')
    m_state_dict = torch.load(model_path)
    best_model = DTIPredictor(node_feat_size=35, edge_feat_size=17, hidden_feat_size=256, metadata=metadata, config=config, device=device).to(device)
    best_model.load_state_dict(m_state_dict)
    best_model.eval()

    for i, data in enumerate(test_loader, 0):
        with torch.no_grad():
            data = set_gpu(data, device)
            pred_lp, pred_pl, aff = best_model(data)
            # predict = best_model(data)
            # predict = (pred_lp+pred_pl)/2
            predict = aff
            p_affinity.extend(predict.cpu().tolist())
            y_affinity.extend(data[0].y.cpu().tolist())

    affinity_err = metrics_reg(targets=y_affinity,predicts=p_affinity)
    ## 如果不是pt结尾，就记录在文件夹下的 metrics_log.txt 里，如果是pt结尾，就说明是直接传入的模型文件，记录到同级目录的metrics_log.txt，没有就新建文件。
    if not kf_filepath.endswith('.pt'):
        log_path = os.path.join(kf_filepath, "metrics_log.txt")
    else:
        log_path = os.path.join(os.path.dirname(kf_filepath), "metrics_log.txt")
    with open(log_path, "a") as f_log:
        str_log = 'pdbbind2019: mae: '+ str(affinity_err[0]) + ' rmse: '+ str(affinity_err[1]) + ' r: '+ str(affinity_err[2]) +' sd: '+ str(affinity_err[3]) + '\n'
        f_log.write(str_log)
    print(f"2019 Results: RMSE={affinity_err[1]:.4f}, R={affinity_err[2]:.4f}")
    return {
        "mae": affinity_err[0],
        "rmse": affinity_err[1],
        "r": affinity_err[2],
        "sd": affinity_err[3],
    }

def my_test_2013(test_loader, metadata, kf_filepath, config):
    p_affinity = []
    y_affinity = []

    if kf_filepath.endswith('.pt'):
        model_path = kf_filepath    
    else:
        model_path = os.path.join(kf_filepath, 'best_model.pt')
    m_state_dict = torch.load(model_path)
    best_model = DTIPredictor(node_feat_size=35, edge_feat_size=17, hidden_feat_size=256, metadata=metadata, config=config, device=device).to(device)
    best_model.load_state_dict(m_state_dict)
    best_model.eval()

    for i, data in enumerate(test_loader, 0):
        with torch.no_grad():
            data = set_gpu(data, device)
            pred_lp, pred_pl,aff = best_model(data)
            # predict = best_model(data)
            # predict = (pred_lp+pred_pl)/2
            predict = aff
            p_affinity.extend(predict.cpu().tolist())
            y_affinity.extend(data[0].y.cpu().tolist())

    affinity_err = metrics_reg(targets=y_affinity,predicts=p_affinity)
    ## 如果不是pt结尾，就记录在文件夹下的 metrics_log.txt 里，如果是pt结尾，就说明是直接传入的模型文件，记录到同级目录的metrics_log.txt，没有就新建文件。
    if not kf_filepath.endswith('.pt'):
        log_path = os.path.join(kf_filepath, "metrics_log.txt")
    else:
        log_path = os.path.join(os.path.dirname(kf_filepath), "metrics_log.txt")
    with open(log_path, "a") as f_log:
        str_log = 'pdbbind2013: mae: '+ str(affinity_err[0]) + ' rmse: '+ str(affinity_err[1]) + ' r: '+ str(affinity_err[2]) +' sd: '+ str(affinity_err[3]) + '\n'
        f_log.write(str_log)

    print(f"2013 Results: RMSE={affinity_err[1]:.4f}, R={affinity_err[2]:.4f}")
    return {
        "mae": affinity_err[0],
        "rmse": affinity_err[1],
        "r": affinity_err[2],
        "sd": affinity_err[3],
    }

# === 新增：核心测试逻辑 ===
def my_test_bdb(test_loader, metadata, kf_filepath, config):
    p_affinity = []
    y_affinity = []
    if kf_filepath.endswith('.pt'):
        model_path = kf_filepath    
    else:
        model_path = os.path.join(kf_filepath, 'best_model.pt')
    m_state_dict = torch.load(model_path)
    best_model = DTIPredictor(node_feat_size=35, edge_feat_size=17, hidden_feat_size=256, metadata=metadata, config=config, device=device).to(device)
    best_model.load_state_dict(m_state_dict)
    best_model.eval()

    print(f"Start testing on BDB2020+ ... (Total batches: {len(test_loader)})")
    for i, data in enumerate(test_loader, 0):
        if data is None: continue
        with torch.no_grad():
            data = set_gpu(data, device)
            pred_lp, pred_pl,aff = best_model(data)
            # predict = best_model(data)
            # predict = (pred_lp+pred_pl)/2
            predict = aff
            p_affinity.extend(predict.cpu().tolist())
            y_affinity.extend(data[0].y.cpu().tolist())

    affinity_err = metrics_reg(targets=y_affinity,predicts=p_affinity)
    print(f"BDB2020+ Results: RMSE={affinity_err[1]:.4f}, R={affinity_err[2]:.4f}")

    if not kf_filepath.endswith('.pt'):
        log_path = os.path.join(kf_filepath, "metrics_log.txt")
    else:
        log_path = os.path.join(os.path.dirname(kf_filepath), "metrics_log.txt")
    with open(log_path, "a") as f_log:
        str_log = 'bdb2020+: mae: '+ str(affinity_err[0]) + ' rmse: '+ str(affinity_err[1]) + ' r: '+ str(affinity_err[2]) +' sd: '+ str(affinity_err[3]) + '\n'
        f_log.write(str_log)
    print(f"BDB2020+ Results: RMSE={affinity_err[1]:.4f}, R={affinity_err[2]:.4f}")
    return {
        "mae": affinity_err[0],
        "rmse": affinity_err[1],
        "r": affinity_err[2],
        "sd": affinity_err[3],
    }

def test_2019(bsz, compute, output):
    with open("./configs/config.yml", 'r') as f:
        config = EasyDict(yaml.safe_load(f))
    compute_surface = compute
    # # test 2019
    dataset_path_2019 = './data/PdbBind2019/pdb_files/'
    test_list_2019=pd.read_csv('./data/test2019.csv')
    if compute_surface:
        test_set_2019 = Com_Dataset(dataset_path_2019, test_list_2019, graph_type='Graph_EHIGN', dis_threshold=5., create=True)
        batch_size = 1
        metadata = test_set_2019[0][1].metadata()
        model = DTIPredictor(node_feat_size=35, edge_feat_size=17, hidden_feat_size=256, layer_num=3,metadata=metadata, config=config, device=device).to(device)
        test_loader = DataLoader(dataset=test_set_2019, batch_size=batch_size, collate_fn=collate_fn)
        iterate_surface_precompute(test_loader, model.mfe_predictor.pmn.protein_surface_encoder, device)
    batch_size = bsz
    test_set_2019 = Com_Dataset(dataset_path_2019, test_list_2019, graph_type='Graph_EHIGN', dis_threshold=5., create=True,surf=True)
    metadata=test_set_2019[0][1].metadata()
    test_loader = DataLoader(dataset=test_set_2019, batch_size=1, collate_fn=collate_fn)
    filepath = output
    return my_test_2019(test_loader, metadata, filepath, config)
    
def test_2013(bsz, compute, output):
    with open("./configs/config.yml", 'r') as f:
        config = EasyDict(yaml.safe_load(f))
    compute_surface = compute
    # # test 2013
    dataset_path_2013 = './data/PdbBind2013/pdb_files/'
    test_list_2013=pd.read_csv('./data/test2013.csv')
    if compute_surface:
        test_set_2013 = Com_Dataset(dataset_path_2013, test_list_2013, graph_type='Graph_EHIGN', dis_threshold=5., create=True)
        batch_size = 1
        metadata = test_set_2013[0][1].metadata()
        model = DTIPredictor(node_feat_size=35, edge_feat_size=17, hidden_feat_size=256, layer_num=3,metadata=metadata, config=config, device=device).to(device)
        test_loader = DataLoader(dataset=test_set_2013, batch_size=batch_size, collate_fn=collate_fn)
        iterate_surface_precompute(test_loader, model.mfe_predictor.pmn.protein_surface_encoder, device)
    batch_size = bsz
    test_set_2013 = Com_Dataset(dataset_path_2013, test_list_2013, graph_type='Graph_EHIGN', dis_threshold=5., create=True,surf=True)
    metadata=test_set_2013[0][1].metadata()
    test_loader = DataLoader(dataset=test_set_2013, batch_size=1, collate_fn=collate_fn)
    filepath = output
    return my_test_2013(test_loader, metadata, filepath, config)

# === 新增：数据集加载与准备逻辑 ===
def test_bdb(bsz, compute, output):
    with open("./configs/config.yml", 'r') as f:
        config = EasyDict(yaml.safe_load(f))
    compute_surface = compute
    
    # BDB2020+ 路径配置
    bdb_dir = '/home/lh/workspace/EHIGN_PLA/data/BDB2020+/dataset'
    bdb_csv = '/home/lh/workspace/EHIGN_PLA/data/BDB2020+/BDB2020+formatted.csv'
    
    if not os.path.exists(bdb_csv):
        print(f"Skipping BDB2020+: CSV not found at {bdb_csv}")
        return None

    test_list_bdb = pd.read_csv(bdb_csv)
    
    # 表面预生成逻辑
    if compute_surface:
        print("Pre-computing surfaces for BDB2020+ ...")
        test_set_bdb = Com_Dataset(bdb_dir, test_list_bdb, graph_type='Graph_EHIGN', dis_threshold=5., create=True, surf=False)
        batch_size = 1 # 生成表面时强制 batch=1
        metadata = test_set_bdb[0][1].metadata()
        model = DTIPredictor(node_feat_size=35, edge_feat_size=17, hidden_feat_size=256, layer_num=3, metadata=metadata, config=config, device=device).to(device)
        test_loader = DataLoader(dataset=test_set_bdb, batch_size=batch_size, collate_fn=collate_fn)
        iterate_surface_precompute(test_loader, model.mfe_predictor.pmn.protein_surface_encoder, device)
        # 释放显存
        del model, test_loader, test_set_bdb
        torch.cuda.empty_cache()

    # 正式测试加载 (surf=True)
    batch_size = bsz
    # 注意：如果数据量大，可以将 batch_size 设大一点，不一定是 1
    test_set_bdb = Com_Dataset(bdb_dir, test_list_bdb, graph_type='Graph_EHIGN', dis_threshold=5., create=True, surf=True)
    metadata = test_set_bdb[0][1].metadata()
    test_loader = DataLoader(dataset=test_set_bdb, batch_size=batch_size, collate_fn=collate_fn)
    filepath = output
    return my_test_bdb(test_loader, metadata, filepath, config)

    
if __name__ == '__main__':
    batch_size = 1
    compute_surface = False # 如果 BDB 是第一次跑，可能需要把这里临时改为 True，或者依赖 train 过程生成的
    # filepath = './output2026_3_06/'
    filepath = os.environ.get('ORIGINAL_TEST_MODEL', '').strip()
    if not filepath:
        vanilla_root = '/home/wbw/isgn/vanilla'
        latest_model_path = None
        latest_mtime = -1.0
        if os.path.isdir(vanilla_root):
            for root, _, files in os.walk(vanilla_root):
                if 'best_model.pt' not in files:
                    continue
                candidate_path = os.path.join(root, 'best_model.pt')
                try:
                    candidate_mtime = os.path.getmtime(candidate_path)
                except OSError:
                    continue
                if candidate_mtime > latest_mtime:
                    latest_mtime = candidate_mtime
                    latest_model_path = candidate_path
        filepath = latest_model_path or '/home/wbw/isgn/vanilla/output2026_4_15/best_model.pt'
    
    test_2013(batch_size,compute_surface,filepath)
    test_2019(batch_size,compute_surface,filepath)
    test_bdb(batch_size, compute_surface, filepath) # <--- 新增调用
