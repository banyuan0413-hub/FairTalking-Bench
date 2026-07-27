"""
完整测试脚本：
- 逐帧推理并保存 per-frame CSV
- 按视频均值聚合并保存 per-video CSV
- CSV 文件名包含 AUC/ACC
- 仍可使用你项目里的 get_test_metrics 计算指标（含 video_auc/video_acc）
"""

import os
import re
import csv
import yaml
import time
import random
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter
from tqdm import tqdm

import torch
import torch.backends.cudnn as cudnn
import torch.utils.data
# ====== 你项目内的依赖 ======
from trainer.metrics.utils import get_test_metrics
from dataset.abstract_dataset import DeepfakeAbstractBaseDataset
from model.ds import DS


# ---------------------------
# 基础工具
# ---------------------------
def init_seed(config):
    if config.get('manualSeed', None) is None:
        config['manualSeed'] = random.randint(1, 10000)
    random.seed(config['manualSeed'])
    np.random.seed(config['manualSeed'])
    torch.manual_seed(config['manualSeed'])
    if config.get('cuda', True) and torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['manualSeed'])


def prepare_testing_data(config):
    """返回一个 dict：{ dataset_name: DataLoader }"""
    def get_test_data_loader(cfg, test_name):
        cfg = cfg.copy()
        cfg['test_dataset'] = test_name
        test_set = DeepfakeAbstractBaseDataset(config=cfg, mode='test')
        test_loader = torch.utils.data.DataLoader(
            dataset=test_set,
            batch_size=cfg['test_batchSize'],
            shuffle=False,
            num_workers=int(cfg['workers']),
            collate_fn=test_set.collate_fn,
            drop_last=False
        )
        return test_loader

    loaders = {}
    # 允许 yaml 里是 str 时转成 list
    td = config['test_dataset']
    if isinstance(td, str):
        td = [td]
    for name in td:
        loaders[name] = get_test_data_loader(config, name)
    return loaders


@torch.no_grad()
def inference(model, data_dict):
    return model(data_dict, inference=True)


def safe_torch_load(weights_path, device):
    """
    尝试更安全的加载；若失败再回退。
    """
    try:
        # PyTorch 2.4+ 支持；老版本会报错则回退
        return torch.load(weights_path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(weights_path, map_location=device)


def get_video_id_from_path(image_path: str) -> str:
    """
    按你的路径约定：
    .../<Method>/frames/<video_dir>/<frame>.png
                           ^^^^^^^^^^
    这里取倒数第二级目录作为 video_id。
    如约定不同，请按需修改。
    """
    p = Path(image_path)
    return p.parent.name  # e.g. "2904_Fake_JoyVASA"


# ---------------------------
# 核心：逐帧测试 + 保存
# ---------------------------
def test_one_dataset(model, data_loader):
    """
    对单个 DataLoader（一个测试集）逐帧推理，返回：
    - preds: np.ndarray [N]，每帧概率
    - labels: np.ndarray [N]，每帧标签（注意：你上游可能已做 0/1 二值化）
    - paths: list[str] [N]，每帧的路径（用于视频聚合与可追溯）
    """
    model.eval()
    preds_all, labels_all, paths_all = [], [], []

    # 如果 batch 里没有路径字段，就用 dataset 的全路径顺序 + 索引偏移的方式来对齐
    dataset_paths = getattr(data_loader.dataset, "data_dict", {}).get("image", None)
    running_idx = 0

    for i, data_dict in tqdm(enumerate(data_loader), total=len(data_loader)):
        # 拿到数据
        data, label, mask, landmark = (
            data_dict['image'],
            data_dict['label'],
            data_dict['mask'],
            data_dict['landmark']
        )

        # 你原来的二值化（如已在 Dataset 做过，可去掉）
        label = torch.where(label != 0, 1, 0)

        # 放设备（模型内部可能自己处理 device，这里保持一致）
        device = next(model.parameters()).device
        data_dict['image'] = data.to(device)
        data_dict['label'] = label.to(device)
        if mask is not None:
            data_dict['mask'] = mask.to(device)
        if landmark is not None:
            data_dict['landmark'] = landmark.to(device)

        # 前向
        out = inference(model, data_dict)
        prob = out['prob'].detach().float().cpu().numpy()
        lab = data_dict['label'].detach().long().cpu().numpy()

        preds_all.extend(prob.tolist())
        labels_all.extend(lab.tolist())

        # 批内路径来源：
        if 'image_path' in data_dict:
            # 如果 collate_fn 已经给出路径，直接用
            batch_paths = list(data_dict['image_path'])
        elif isinstance(data_dict.get('image'), torch.Tensor) and dataset_paths is not None:
            # 按顺序切片（依赖 shuffle=False）
            bs = lab.shape[0]
            batch_paths = dataset_paths[running_idx: running_idx + bs]
            running_idx += bs
        else:
            # 实在取不到路径，用占位
            bs = lab.shape[0]
            batch_paths = [f"UNKNOWN_{i}_{j}" for j in range(bs)]

        paths_all.extend(batch_paths)

        # 可选：只在第一个 batch 打印
        if i == 0:
            print("[DEBUG] batch image tensor:", data.shape, data.dtype, data.device)
            print("[DEBUG] batch labels (raw first 8):", lab[:8].tolist())
            print("[DEBUG] first 5 img_names:", batch_paths[:5])

    return np.asarray(preds_all), np.asarray(labels_all), list(paths_all)


def aggregate_videos_by_mean(paths, probs, labels):
    """
    按 video_id 聚合帧概率（均值），标签用多数投票。
    返回：
    - video_ids: list[str]
    - video_scores: list[float]
    - video_labels: list[int]
    - video_counts: list[int] 每个视频的帧数
    """
    per_video_probs = defaultdict(list)
    per_video_labels = defaultdict(list)
    for pth, p, y in zip(paths, probs, labels):
        vid = get_video_id_from_path(pth)
        per_video_probs[vid].append(float(p))
        per_video_labels[vid].append(int(y))

    vids, scores, y_vid, counts = [], [], [], []
    inconsistent = 0
    for vid in per_video_probs:
        s = per_video_probs[vid]
        lbls = per_video_labels[vid]
        c = Counter(lbls)
        maj_label, _ = c.most_common(1)[0]
        if len(c) > 1:
            inconsistent += 1
        vids.append(vid)
        scores.append(float(np.mean(s)))
        y_vid.append(int(maj_label))
        counts.append(len(s))

    if inconsistent > 0:
        print(f"[WARN] 有 {inconsistent} 个视频的帧标签不一致，已采用多数投票作为视频标签。")
    return vids, scores, y_vid, counts


def save_frame_csv(save_dir, dataset_name, auc_val, acc_val, paths, probs, labels, tag=""):
    """保存逐帧结果，文件名包含帧级 AUC/ACC"""
    def fmt(x):
        return "nan" if (x is None or (isinstance(x, float) and x != x)) else f"{x:.4f}"

    auc_s, acc_s = fmt(auc_val), fmt(acc_val)
    tag = f"_{tag}" if tag else ""
    fname = f"{dataset_name}_frame_auc{auc_s}_acc{acc_s}{tag}.csv"
    fpath = os.path.join(save_dir, fname)

    with open(fpath, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "prob", "label"])
        for pth, p, y in zip(paths, probs, labels):
            w.writerow([pth, float(p), int(y)])
    return fpath


def save_video_csv(save_dir, dataset_name, video_auc, video_acc, vids, scores, y_vid, counts, tag=""):
    """保存视频级结果，文件名包含视频级 AUC/ACC"""
    def fmt(x):
        return "nan" if (x is None or (isinstance(x, float) and x != x)) else f"{x:.4f}"

    auc_s, acc_s = fmt(video_auc), fmt(video_acc)
    tag = f"_{tag}" if tag else ""
    fname = f"{dataset_name}_video_auc{auc_s}_acc{acc_s}{tag}.csv"
    fpath = os.path.join(save_dir, fname)

    with open(fpath, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "video_score", "video_label", "num_frames"])
        for vid, s, y, n in zip(vids, scores, y_vid, counts):
            w.writerow([vid, float(s), int(y), int(n)])
    return fpath


# ---------------------------
# 汇总评测
# ---------------------------
def test_epoch(model, test_data_loaders, save_root=None, run_tag=""):
    """
    - 对每个测试集逐帧预测
    - 计算帧级/视频级指标（使用项目内的 get_test_metrics）
    - 落盘 per-frame 与 per-video CSV，文件名携带对应 AUC/ACC
    - 返回整个评测字典
    """
    model.eval()
    os.makedirs(save_root, exist_ok=True)

    metrics_all = {}
    summary_rows = [["dataset", "frame_auc", "frame_acc", "video_auc", "video_acc",
                     "num_frames", "num_videos", "frame_csv", "video_csv"]]

    for dataset_name, loader in test_data_loaders.items():
        print(f"\n[INFO] ===== 测试数据集: {dataset_name} =====")
        preds, labels, paths = test_one_dataset(model, loader)

        # 用项目里的工具计算指标（它通常会同时返回帧级和视频级指标）
        metric = get_test_metrics(y_pred=preds, y_true=labels, img_names=paths)
        metrics_all[dataset_name] = metric

        # 取出帧/视频 AUC/ACC（若不存在则为 NaN）
        frame_auc = float(metric.get("auc", float("nan")))
        frame_acc = float(metric.get("acc", float("nan")))
        video_auc = float(metric.get("video_auc", float("nan")))
        video_acc = float(metric.get("video_acc", float("nan")))

        # 打印
        for k, v in metric.items():
            print(f"{k}: {v}")

        # ---- 保存帧级 CSV（文件名带帧级 AUC/ACC）
        frame_csv = save_frame_csv(save_root, dataset_name, frame_auc, frame_acc,
                                   paths, preds, labels, tag=run_tag)
        print(f"[SAVE] per-frame CSV: {frame_csv}")

        # ---- 先按视频聚合（均值），保存视频级 CSV（文件名带视频级 AUC/ACC）
        vids, scores, y_vid, counts = aggregate_videos_by_mean(paths, preds, labels)
        video_csv = save_video_csv(save_root, dataset_name, video_auc, video_acc,
                                   vids, scores, y_vid, counts, tag=run_tag)
        print(f"[SAVE] per-video CSV: {video_csv}")

        summary_rows.append([
            dataset_name,
            f"{frame_auc:.6f}" if frame_auc == frame_auc else "nan",
            f"{frame_acc:.6f}" if frame_acc == frame_acc else "nan",
            f"{video_auc:.6f}" if video_auc == video_auc else "nan",
            f"{video_acc:.6f}" if video_acc == video_acc else "nan",
            len(labels), len(vids),
            frame_csv, video_csv
        ])

    # 写 summary
    summary_path = os.path.join(save_root, "summary.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerows(summary_rows)
    print(f"\n[SUMMARY] 所有结果汇总：{summary_path}")

    return metrics_all


# ---------------------------
# 主函数
# ---------------------------
def main():
    parser = argparse.ArgumentParser(description="Deepfake detector testing (per-frame & per-video)")
    parser.add_argument('--detector_path', type=str, required=True,
                        help='path to detector YAML file (config)')
    parser.add_argument("--test_dataset", nargs="+",
                        help="override test_dataset in YAML (one or more dataset names)")
    parser.add_argument('--weights_path', type=str, required=True,
                        help='path to model weights')
    parser.add_argument('--save_root', type=str, default="./test_results",
                        help='directory to save results')
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 读取配置
    with open(args.detector_path, 'r') as f:
        config = yaml.safe_load(f)

    # 覆盖配置项
    if args.test_dataset:
        config['test_dataset'] = args.test_dataset
    if args.weights_path:
        config['weights_path'] = args.weights_path

    # 初始化随机性
    init_seed(config)

    # cuDNN
    if config.get('cudnn', True):
        cudnn.benchmark = True

    # DataLoader
    test_data_loaders = prepare_testing_data(config)

    # 模型
    model = DS(
        clip_name=config['clip_model_name'],
        adapter_vit_name=config['vit_name'],
        num_quires=config['num_quires'],
        fusion_map=config['fusion_map'],
        mlp_dim=config['mlp_dim'],
        mlp_out_dim=config['mlp_out_dim'],
        head_num=config['head_num'],
        device=config['device'],
    ).to(device)

    # 解析权重名（仅用于日志）
    weights_path = args.weights_path
    stem = Path(weights_path).stem
    m = re.search(r'(\d+)', stem)
    epoch = int(m.group(1)) if m else -1

    # 加载权重
    ckpt = safe_torch_load(weights_path, device=device)
    model.load_state_dict(ckpt, strict=False)
    print(f"===> Load {weights_path} done! (epoch={epoch})")

    # 结果保存目录：save_root/<时间戳>__<权重stem>/
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_tag = stem  # 文件名附带
    save_dir = os.path.join(args.save_root, f"{timestamp}__{stem}")
    os.makedirs(save_dir, exist_ok=True)

    # 评测 & 保存
    _ = test_epoch(model, test_data_loaders, save_root=save_dir, run_tag=run_tag)
    print("===> Test Done!")


if __name__ == '__main__':
    main()
