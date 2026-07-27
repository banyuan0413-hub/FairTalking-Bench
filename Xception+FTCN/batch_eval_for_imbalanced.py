#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量评测脚本（从 txt 列表读取权重路径）：
- 读取一个包含权重路径的 txt 文件，每行一个 ckpt_best.pth 路径
- 自动从路径中解析测试集名（例如包含 'w-oSonic'）
- 对每个模型进行测试，输出视频级 CSV、汇总指标和热力图
"""

import os
import re
import yaml
import random
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve
import matplotlib.pyplot as plt
import torch.backends.cudnn as cudnn

from dataset.abstract_dataset import DeepfakeAbstractBaseDataset
from detectors import DETECTOR

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def init_seed(config):
    if config.get('manualSeed', None) is None:
        config['manualSeed'] = random.randint(1, 10000)
    random.seed(config['manualSeed'])
    torch.manual_seed(config['manualSeed'])
    if config.get('cuda', False):
        torch.cuda.manual_seed_all(config['manualSeed'])


def prepare_testing_data(config, test_name):
    cfg = config.copy()
    cfg['test_dataset'] = test_name
    test_set = DeepfakeAbstractBaseDataset(config=cfg, mode='test')
    loader = torch.utils.data.DataLoader(
        dataset=test_set,
        batch_size=cfg['test_batchSize'],
        shuffle=False,
        num_workers=0,
        collate_fn=test_set.collate_fn,
        drop_last=False
    )
    return loader


@torch.no_grad()
def inference(model, data_dict):
    return model(data_dict, inference=True)


def test_one_dataset(model, loader):
    prob_list, label_list = [], []
    for i, data_dict in tqdm(enumerate(loader), total=len(loader)):
        data, label, mask, landmark = data_dict['image'], data_dict['label'], data_dict['mask'], data_dict['landmark']
        label = torch.where(label != 0, 1, 0)
        data_dict['image'], data_dict['label'] = data.to(device), label.to(device)
        if mask is not None:     data_dict['mask'] = mask.to(device)
        if landmark is not None: data_dict['landmark'] = landmark.to(device)

        out = inference(model, data_dict)
        probs  = out['prob'].detach().cpu().numpy().ravel()
        labels = data_dict['label'].detach().cpu().numpy().ravel()
        prob_list.append(probs)
        label_list.append(labels)

        del out, probs, labels, data_dict
        torch.cuda.empty_cache()

    return np.concatenate(prob_list), np.concatenate(label_list)


def compute_metrics(df):
    y_true = df['label'].values
    y_score = df['fake_probability'].values
    y_pred = df['prediction'].values

    auc = roc_auc_score(y_true, y_score)
    fpr, tpr, _ = roc_curve(y_true, y_score)

    def tpr_at_fpr(target):
        return float(np.interp(target, fpr, tpr))

    T1 = tpr_at_fpr(0.01)
    T0_1 = tpr_at_fpr(0.001)
    fnr = 1 - tpr
    EER = float(fpr[np.nanargmin(np.abs(fnr - fpr))])
    acc = accuracy_score(y_true, y_pred)
    return dict(AUC=auc, T1=T1, T0_1=T0_1, EER=EER, ACC=acc)


def build_video_level_df(loader, probs, labels):
    print("type of data_dict['image']:", type(loader.dataset.data_dict['image']))
    print("first element type:", type(loader.dataset.data_dict['image'][0]))
    print("first element content:", loader.dataset.data_dict['image'][0])
    data_dict = loader.dataset.data_dict
    images = data_dict['image']

    video_names = []
    for p in images:
        # 如果是 list/tuple，取第一帧的路径
        if isinstance(p, (list, tuple)):
            if len(p) == 0:
                # 没有帧就给个占位名，避免再报错
                video_names.append("unknown_video")
                continue
            frame_path = p[0]
        else:
            frame_path = p

        if isinstance(frame_path, str):
            vid_name = os.path.basename(os.path.dirname(frame_path))
        else:
            # 如果依然不是字符串（比如已经变成 tensor 了），再做一个兜底
            vid_name = "unknown_video"

        video_names.append(vid_name)

    # 确保长度一致，否则说明数据对不上
    assert len(video_names) == len(labels) == len(probs), \
        f"len(video_names)={len(video_names)}, len(labels)={len(labels)}, len(probs)={len(probs)}"

    df = pd.DataFrame({
        'video_path': video_names,
        'label': labels,
        'fake_probability': probs
    })
    df_videos = df.groupby('video_path').agg({'fake_probability': 'mean', 'label': 'first'}).reset_index()
    df_videos['prediction'] = (df_videos['fake_probability'] >= 0.5).astype(int)
    return df_videos
    # video_names = [os.path.basename(os.path.dirname(p)) for p in data_dict['image']]
    # df = pd.DataFrame({
    #     'video_path': video_names,
    #     'label': labels,
    #     'fake_probability': probs
    # })
    # df_videos = df.groupby('video_path').agg({'fake_probability': 'mean', 'label': 'first'}).reset_index()
    # df_videos['prediction'] = (df_videos['fake_probability'] >= 0.5).astype(int)
    # return df_videos


def load_model(config, ckpt_path):
    model_class = DETECTOR[config['model_name']]
    model = model_class(config).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    if 'state_dict' in ckpt:
        ckpt = ckpt['state_dict']
    new_ckpt = {k.replace('module.', ''): v for k, v in ckpt.items()}
    model.load_state_dict(new_ckpt, strict=True)
    model.eval()
    return model


def extract_dataset_name(path):
    """从路径中提取 w-oXXX 或 Fake_XXX 段落"""
    m = re.search(r"imbalanced([A-Za-z0-9_]+)", path)
    if m:
        return f"imbalanced{m.group(1)}"
    # else:
    #     return f"imbalanced{m.group(1)}"
    # fallback: 最后一个目录名
    return os.path.basename(os.path.dirname(path))


def plot_heatmap(csv_path, out_path):
    df = pd.read_csv(csv_path)
    cols = ['AUC', 'T1', 'T0.1', 'EER', 'ACC']
    data = df.set_index('Dataset')[cols]
    plt.figure(figsize=(8, max(3, 0.5 * len(data))))
    im = plt.imshow(data, aspect='auto', cmap='coolwarm')
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.yticks(np.arange(len(data)), data.index)
    plt.xticks(np.arange(len(cols)), cols)
    plt.title("Evaluation Metrics Heatmap")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            plt.text(j, i, f"{data.iloc[i, j]:.3f}", ha='center', va='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights_list', type=str, required=True,
                        help='txt文件路径，每行一个ckpt_best.pth')
    parser.add_argument('--detector_path', type=str,
                        default='./training/config/detector/xception.yaml')
    parser.add_argument('--test_config', type=str,
                        default='./training/config/test_config.yaml')
    parser.add_argument('--out_root', type=str,
                        default='./training/results/imbalanced')
    parser.add_argument('--summary_name', type=str, default='metrics_summary.csv')
    args = parser.parse_args()

    os.makedirs(args.out_root, exist_ok=True)
    with open(args.detector_path) as f:
        config = yaml.safe_load(f)
    with open(args.test_config) as f:
        config2 = yaml.safe_load(f)
    config.update(config2)

    init_seed(config)
    if config.get('cudnn', False):
        cudnn.benchmark = True

    with open(args.weights_list) as f:
        weight_paths = [line.strip() for line in f if line.strip()]

    summary_rows = []

    for wpath in weight_paths:
        test_name = extract_dataset_name(wpath)
        print(f"\n=== Evaluating {test_name} ===")
        loader = prepare_testing_data(config, test_name)
        model = load_model(config, wpath)
        probs, labels = test_one_dataset(model, loader)
        df_videos = build_video_level_df(loader, probs, labels)

        save_path = os.path.join(args.out_root, f"Predict_{test_name}.csv")
        df_videos.to_csv(save_path, index=False)
        print(f"[Saved] {save_path}")

        metrics = compute_metrics(df_videos)
        summary_rows.append({
            'Dataset': test_name,
            'AUC': metrics['AUC'],
            'T1': metrics['T1'],
            'T0.1': metrics['T0_1'],
            'EER': metrics['EER'],
            'ACC': metrics['ACC'],
            'CSV': save_path
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(args.out_root, args.summary_name)
    summary_df.to_csv(summary_csv, index=False)
    print(f"\n[Saved] Summary metrics -> {summary_csv}")

    heatmap_path = os.path.join(args.out_root, "metrics_heatmap.png")
    plot_heatmap(summary_csv, heatmap_path)
    print(f"[Saved] Heatmap -> {heatmap_path}")


if __name__ == '__main__':
    main()
