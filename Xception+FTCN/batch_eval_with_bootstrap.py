import os
import re
import yaml
import random
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve
from sklearn.utils import resample
import torch.backends.cudnn as cudnn

# 导入项目组件
from dataset.abstract_dataset import DeepfakeAbstractBaseDataset
from detectors import DETECTOR

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 辅助函数：公平性指标计算核心逻辑
# ==========================================
def calculate_fairness_metrics(df, subgroup_col, label_col='label', pred_col='prediction'):
    """根据子群计算 F_FPR, F_OAE, F_DP, F_MEO"""
    subgroups = df[subgroup_col].unique()
    subgroups = [g for g in subgroups if pd.notna(g) and str(g).strip() != '']
    if len(subgroups) == 0: return None

    # 计算全局 FPR
    negatives_overall = df[df[label_col] == 0]
    fpr_overall = (negatives_overall[pred_col] == 1).mean() if len(negatives_overall) > 0 else 0.0

    group_stats = []
    f_fpr_sum = 0.0

    for group in subgroups:
        group_df = df[df[subgroup_col] == group]
        neg = group_df[group_df[label_col] == 0]
        pos = group_df[group_df[label_col] == 1]

        # 基础率计算
        g_fpr = (neg[pred_col] == 1).mean() if len(neg) > 0 else 0.0
        g_acc = (group_df[pred_col] == group_df[label_col]).mean()
        g_pr1 = (group_df[pred_col] == 1).mean()
        g_tpr = (pos[pred_col] == 1).mean() if len(pos) > 0 else np.nan
        g_tnr = (neg[pred_col] == 0).mean() if len(neg) > 0 else np.nan

        if len(neg) > 0: f_fpr_sum += abs(g_fpr - fpr_overall)
        group_stats.append({'acc': g_acc, 'pr1': g_pr1, 'tpr': g_tpr, 'tnr': g_tnr, 'fpr': g_fpr})

    # 计算差异指标
    def get_diff(vals):
        v = [x for x in vals if not pd.isna(x)]
        return (max(v) - min(v)) if v else 0.0

    f_oae = get_diff([s['acc'] for s in group_stats])
    f_dp = get_diff([s['pr1'] for s in group_stats])
    tprs = [s['tpr'] for s in group_stats]
    tnrs = [s['tnr'] for s in group_stats]
    f_meo = max(get_diff(tprs), get_diff(tnrs))

    return {'F_FPR': f_fpr_sum, 'F_OAE': f_oae, 'F_DP': f_dp, 'F_MEO': f_meo}

def extract_basename(path):
    if not isinstance(path, str): return path
    match = re.search(r'^(\d+_(?:Real|Fake))', path)
    return match.group(1) if match else path

# ... (init_seed, prepare_testing_data, inference, test_one_dataset, load_model 保持不变) ...
def init_seed(config):
    seed = config.get('manualSeed', 10000)
    random.seed(seed)
    torch.manual_seed(seed)
    if config.get('cuda', False): torch.cuda.manual_seed_all(seed)

def prepare_testing_data(config, test_name):
    cfg = config.copy()
    cfg['test_dataset'] = test_name
    test_set = DeepfakeAbstractBaseDataset(config=cfg, mode='test')
    loader = torch.utils.data.DataLoader(dataset=test_set, batch_size=cfg.get('test_batchSize', 32), shuffle=False, num_workers=4, collate_fn=test_set.collate_fn, drop_last=False)
    return loader

@torch.no_grad()
def inference(model, data_dict):
    return model(data_dict, inference=True)

def test_one_dataset(model, loader):
    prob_list, label_list = [], []
    model.eval()
    for i, data_dict in tqdm(enumerate(loader), total=len(loader), desc="Inference"):
        data, label = data_dict['image'], data_dict['label']
        label = torch.where(label != 0, 1, 0)
        data_dict['image'], data_dict['label'] = data.to(device), label.to(device)
        if data_dict.get('mask') is not None: data_dict['mask'] = data_dict['mask'].to(device)
        if data_dict.get('landmark') is not None: data_dict['landmark'] = data_dict['landmark'].to(device)
        out = inference(model, data_dict)
        prob_list.append(out['prob'].detach().cpu().numpy().ravel())
        label_list.append(data_dict['label'].detach().cpu().numpy().ravel())
    return np.concatenate(prob_list), np.concatenate(label_list)

def load_model(config, ckpt_path):
    model_class = DETECTOR[config['model_name']]
    model = model_class(config).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
    new_ckpt = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(new_ckpt, strict=True)
    return model

def build_video_level_df(loader, probs, labels, df_attr):
    # 构建基础结果
    images = loader.dataset.data_dict['image']
    video_names = [os.path.basename(os.path.dirname(p[0] if isinstance(p, (list, tuple)) else p)) for p in images]
    df = pd.DataFrame({'video_path': video_names, 'label': labels, 'fake_probability': probs})
    df_videos = df.groupby('video_path').agg({'fake_probability': 'mean', 'label': 'first'}).reset_index()
    df_videos['prediction'] = (df_videos['fake_probability'] >= 0.5).astype(int)

    # 合并公平性属性
    df_videos['basename_key'] = df_videos['video_path'].apply(extract_basename)
    df_merged = pd.merge(df_videos, df_attr, left_on='basename_key', right_on='basename', how='left')
    
    # 填充 Unknown 并创建交叉子群
    for col in ['gender', 'race4', 'age_group']:
        df_merged[col] = df_merged[col].fillna('Unknown')
    df_merged['subgroup_gra'] = df_merged['gender'].astype(str) + '-' + df_merged['race4'].astype(str) + '-' + df_merged['age_group'].astype(str)
    
    return df_merged

def compute_all_metrics_bootstrap(df_merged, n_iterations=1000):
    all_metrics = []
    y_true_all = df_merged['label'].values
    y_score_all = df_merged['fake_probability'].values
    
    print(f"Running Bootstrap with Fairness Metrics ({n_iterations} iterations)...")
    for i in range(n_iterations):
        # 采样索引
        idx = resample(np.arange(len(df_merged)), replace=True)
        sample_df = df_merged.iloc[idx].copy()
        
        if len(sample_df['label'].unique()) < 2: continue

        # 1. 性能指标
        fpr, tpr, _ = roc_curve(sample_df['label'], sample_df['fake_probability'])
        auc = roc_auc_score(sample_df['label'], sample_df['fake_probability'])
        acc = accuracy_score(sample_df['label'], sample_df['prediction'])
        t1 = float(np.interp(0.01, fpr, tpr))
        
        # 2. 公平性指标 (场景：Gender + Race + Age)
        fair = calculate_fairness_metrics(sample_df, 'subgroup_gra')
        
        if fair:
            all_metrics.append([auc, acc, t1, fair['F_FPR'], fair['F_OAE'], fair['F_DP'], fair['F_MEO']])

    # 计算统计分布
    metrics_arr = np.array(all_metrics)
    means = np.mean(metrics_arr, axis=0)
    stds = np.std(metrics_arr, axis=0)
    
    names = ['AUC', 'ACC', 'T@1%', 'F_FPR', 'F_OAE', 'F_DP', 'F_MEO']
    res = {}
    for i, name in enumerate(names):
        res[name] = (means[i], stds[i])
    return res

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--weight_path', type=str, required=True)
    parser.add_argument('--attr_file', type=str, default='./Fairness-Eval/test.csv')
    parser.add_argument('--detector_path', type=str, default='./training/config/detector/xception.yaml')
    parser.add_argument('--test_config', type=str, default='./training/config/test_config.yaml')
    parser.add_argument('--out_root', type=str, default='./training/results/imbalanced')
    parser.add_argument('--n_iter', type=int, default=1000)
    args = parser.parse_args()

    # 加载配置和属性文件
    with open(args.detector_path) as f: config = yaml.safe_load(f)
    with open(args.test_config) as f: config2 = yaml.safe_load(f)
    config.update(config2)
    df_attr = pd.read_csv(args.attr_file)
    init_seed(config)

    # 推理
    m_name = re.search(r"imbalanced([A-Za-z0-9_]+)", args.weight_path)
    test_name = f"imbalanced{m_name.group(1)}" if m_name else os.path.basename(os.path.dirname(args.weight_path))
    
    loader = prepare_testing_data(config, test_name)
    model = load_model(config, args.weight_path)
    probs, labels = test_one_dataset(model, loader)
    
    # 构建包含公平性属性的 DataFrame
    df_merged = build_video_level_df(loader, probs, labels, df_attr)
    
    # 统计计算
    stats = compute_all_metrics_bootstrap(df_merged, n_iterations=args.n_iter)
    
    print(f"\nResults for {test_name} (Gender-Race-Age Subgroups):")
    for k, v in stats.items():
        print(f"  {k}: {v[0]:.4f} ± {v[1]:.4f}")

    # 保存
    res_df = pd.DataFrame([{k: f"{v[0]:.5f} ± {v[1]:.5f}" for k, v in stats.items()}])
    res_df['Dataset'] = test_name
    res_df.to_csv(os.path.join(args.out_root, f"Stat_Fairness_{test_name}.csv"), index=False)

if __name__ == '__main__':
    main()