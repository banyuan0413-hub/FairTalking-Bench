"""
完整测试脚本（修改版）：
- 逐帧推理并保存 per-frame CSV
- 按视频均值聚合并保存 per-video CSV
- CSV 文件名包含 AUC/ACC
- 新增：计算模型单帧 FLOPs 和 参数量，并保存到 complexity.csv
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

# ====== 新增依赖 ======
try:
    from thop import profile
except ImportError:
    print("[ERROR] 请先安装 thop: pip install thop")
    exit(1)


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
    try:
        return torch.load(weights_path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(weights_path, map_location=device)


def get_video_id_from_path(image_path: str) -> str:
    p = Path(image_path)
    return p.parent.name

# ---------------------------
# 最终修复版 v4：使用标量 Tensor 解决所有形状问题
# ---------------------------
def calculate_complexity(model, config, device):
    """
    计算单帧输入的 FLOPs (G) 和 Params (M)
    修复：将 if_boundary 设为标量 Tensor (0.0)，自动适配 [B, Q, L] 或 [B, C, H, W] 等任意形状
    """
    class ModelWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        
        def forward(self, x):
            batch_size = x.size(0)
            data_dict = {
                'image': x, 
                'label': torch.zeros(batch_size, device=x.device).long(),
                'mask': None, 
                'landmark': None,
                
                # ===> 终极修复 <===
                # 使用标量 0.0 (float32)，它没有维度，可以与任意形状的 x 相乘而不改变 x 的维度
                # 同时它是一个 Tensor，满足 .to(device) 的需求
                'if_boundary': torch.tensor(0.0, device=x.device),
                
                'image_path': ["dummy_path"] * batch_size
            }
            return self.model(data_dict, inference=True)

    # 1. 确定输入尺寸
    img_size = config.get('resolution', config.get('image_size', 256))
    
    # 2. 构造 Dummy Input (保持 Batch=2 以防止 squeeze 错误)
    dummy_bs = 2
    dummy_input = torch.randn(dummy_bs, 3, img_size, img_size).to(device)
    
    # 3. 包装模型
    wrapper = ModelWrapper(model)
    wrapper.eval()

    print(f"\n[INFO] 正在计算 FLOPs/Params (Input Size: {img_size}x{img_size}, Batch={dummy_bs})...")
    
    try:
        # custom_ops 可以处理某些不支持的算子
        macs, params = profile(wrapper, inputs=(dummy_input, ), verbose=False)
        
        # 结果修正：macs 是 2 张图的总量，除以 2 得到单帧
        flops_g = (macs / dummy_bs) / 1e9
        params_m = params / 1e6
        
        print(f"[RESULT] FLOPs: {flops_g:.4f} G")
        print(f"[RESULT] Params: {params_m:.4f} M")
        
        return flops_g, params_m, img_size
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[WARN] 计算复杂度失败: {e}")
        return 0.0, 0.0, img_size








def save_complexity_csv(save_dir, dataset_names, total_frames, total_videos, flops, params, img_size, tag=""):
    """保存复杂度与统计信息到 CSV"""
    tag = f"_{tag}" if tag else ""
    fname = f"complexity_report{tag}.csv"
    fpath = os.path.join(save_dir, fname)
    
    with open(fpath, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["datasets", "input_size", "FLOPs(G)", "Params(M)", "total_frames", "total_videos"])
        w.writerow([
            "+".join(dataset_names),
            f"{img_size}x{img_size}",
            f"{flops:.4f}",
            f"{params:.4f}",
            total_frames,
            total_videos
        ])
    print(f"[SAVE] Complexity Report: {fpath}")


# ---------------------------
# 核心：逐帧测试 + 保存 (保持原有逻辑)
# ---------------------------
def test_one_dataset(model, data_loader):
    model.eval()
    preds_all, labels_all, paths_all = [], [], []
    dataset_paths = getattr(data_loader.dataset, "data_dict", {}).get("image", None)
    running_idx = 0

    for i, data_dict in tqdm(enumerate(data_loader), total=len(data_loader)):
        data, label, mask, landmark = (
            data_dict['image'],
            data_dict['label'],
            data_dict['mask'],
            data_dict['landmark']
        )

        label = torch.where(label != 0, 1, 0)
        device = next(model.parameters()).device
        data_dict['image'] = data.to(device)
        data_dict['label'] = label.to(device)
        if mask is not None:
            data_dict['mask'] = mask.to(device)
        if landmark is not None:
            data_dict['landmark'] = landmark.to(device)

        out = inference(model, data_dict)
        prob = out['prob'].detach().float().cpu().numpy()
        lab = data_dict['label'].detach().long().cpu().numpy()

        preds_all.extend(prob.tolist())
        labels_all.extend(lab.tolist())

        if 'image_path' in data_dict:
            batch_paths = list(data_dict['image_path'])
        elif isinstance(data_dict.get('image'), torch.Tensor) and dataset_paths is not None:
            bs = lab.shape[0]
            batch_paths = dataset_paths[running_idx: running_idx + bs]
            running_idx += bs
        else:
            bs = lab.shape[0]
            batch_paths = [f"UNKNOWN_{i}_{j}" for j in range(bs)]
        paths_all.extend(batch_paths)

    return np.asarray(preds_all), np.asarray(labels_all), list(paths_all)


def aggregate_videos_by_mean(paths, probs, labels):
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
    def fmt(x): return "nan" if (x is None or (isinstance(x, float) and x != x)) else f"{x:.4f}"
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
    def fmt(x): return "nan" if (x is None or (isinstance(x, float) and x != x)) else f"{x:.4f}"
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


def test_epoch(model, test_data_loaders, save_root=None, run_tag=""):
    model.eval()
    os.makedirs(save_root, exist_ok=True)

    metrics_all = {}
    summary_rows = [["dataset", "frame_auc", "frame_acc", "video_auc", "video_acc",
                     "num_frames", "num_videos", "frame_csv", "video_csv"]]

    # 用于汇总所有数据集的统计信息，以便最后写入 complexity csv
    total_frames_all_datasets = 0
    total_videos_all_datasets = 0
    dataset_names = []

    for dataset_name, loader in test_data_loaders.items():
        print(f"\n[INFO] ===== 测试数据集: {dataset_name} =====")
        dataset_names.append(dataset_name)
        preds, labels, paths = test_one_dataset(model, loader)

        metric = get_test_metrics(y_pred=preds, y_true=labels, img_names=paths)
        metrics_all[dataset_name] = metric

        frame_auc = float(metric.get("auc", float("nan")))
        frame_acc = float(metric.get("acc", float("nan")))
        video_auc = float(metric.get("video_auc", float("nan")))
        video_acc = float(metric.get("video_acc", float("nan")))

        for k, v in metric.items():
            print(f"{k}: {v}")

        frame_csv = save_frame_csv(save_root, dataset_name, frame_auc, frame_acc,
                                   paths, preds, labels, tag=run_tag)
        print(f"[SAVE] per-frame CSV: {frame_csv}")

        vids, scores, y_vid, counts = aggregate_videos_by_mean(paths, preds, labels)
        video_csv = save_video_csv(save_root, dataset_name, video_auc, video_acc,
                                   vids, scores, y_vid, counts, tag=run_tag)
        print(f"[SAVE] per-video CSV: {video_csv}")

        current_frames = len(labels)
        current_videos = len(vids)
        total_frames_all_datasets += current_frames
        total_videos_all_datasets += current_videos

        summary_rows.append([
            dataset_name,
            f"{frame_auc:.6f}" if frame_auc == frame_auc else "nan",
            f"{frame_acc:.6f}" if frame_acc == frame_acc else "nan",
            f"{video_auc:.6f}" if video_auc == video_auc else "nan",
            f"{video_acc:.6f}" if video_acc == video_acc else "nan",
            current_frames, current_videos,
            frame_csv, video_csv
        ])

    summary_path = os.path.join(save_root, "summary.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerows(summary_rows)
    print(f"\n[SUMMARY] 所有结果汇总：{summary_path}")

    return metrics_all, dataset_names, total_frames_all_datasets, total_videos_all_datasets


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

    with open(args.detector_path, 'r') as f:
        config = yaml.safe_load(f)

    if args.test_dataset:
        config['test_dataset'] = args.test_dataset
    if args.weights_path:
        config['weights_path'] = args.weights_path

    init_seed(config)

    if config.get('cudnn', True):
        cudnn.benchmark = True

    test_data_loaders = prepare_testing_data(config)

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

    weights_path = args.weights_path
    stem = Path(weights_path).stem
    m = re.search(r'(\d+)', stem)
    epoch = int(m.group(1)) if m else -1
    ckpt = safe_torch_load(weights_path, device=device)
    model.load_state_dict(ckpt, strict=False)
    print(f"===> Load {weights_path} done! (epoch={epoch})")

    # ================= 调用修复后的函数 =================
    # 不需要传 loader 了
    flops_g, params_m, img_size = calculate_complexity(model, config, device)
    # ==================================================

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_tag = stem
    save_dir = os.path.join(args.save_root, f"{timestamp}__{stem}")
    os.makedirs(save_dir, exist_ok=True)

    # ====> 步骤 2: 运行推理并统计帧数 <====
    _, dataset_names, total_frames, total_videos = test_epoch(model, test_data_loaders, save_root=save_dir, run_tag=run_tag)

    # ====> 步骤 3: 保存复杂度与统计 CSV <====
    save_complexity_csv(save_dir, dataset_names, total_frames, total_videos, flops_g, params_m, img_size, tag=run_tag)
    
    print("===> Test Done!")


if __name__ == '__main__':
    main()