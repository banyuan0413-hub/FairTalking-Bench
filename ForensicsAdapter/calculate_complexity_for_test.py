"""
计算测试代码的模型复杂度：
- 计算模型参数量
- 计算单帧推理的FLOPs（GFLOPs）
- 统计测试过程中的总帧数
- 保存结果到CSV文件
"""

import os
import re
import csv
import yaml
import argparse
import numpy as np
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
import torch.utils.data
from fvcore.nn import FlopCountAnalysis, flop_count
from fvcore.nn.jit_handles import get_shape

# ====== 项目内的依赖 ======
from dataset.abstract_dataset import DeepfakeAbstractBaseDataset
from model.ds import DS
from test_v2 import (
    init_seed,
    prepare_testing_data,
    test_one_dataset,
    safe_torch_load
)


def get_test_data_loader(cfg, test_name):
    """创建测试数据加载器"""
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


def calculate_model_params(model):
    """计算模型参数量"""
    param_count = sum(p.numel() for p in model.parameters())
    return param_count


def calculate_single_frame_flops(model, config):
    """计算单帧推理的FLOPs（GFLOPs）- 在GPU上计算"""
    # 使用batch_size=2的临时loader获取真实输入结构（避免batch_size=1时的维度问题）
    # 然后除以2得到单帧FLOPs
    temp_config = config.copy()
    temp_config['test_batchSize'] = 2
    temp_config['workers'] = 0  # 避免多进程问题
    
    # 获取测试数据集名称
    test_dataset_name = temp_config['test_dataset']
    if isinstance(test_dataset_name, list):
        test_dataset_name = test_dataset_name[0]
    
    # 创建临时数据加载器
    temp_loader = get_test_data_loader(temp_config, test_dataset_name)
    temp_data_dict = next(iter(temp_loader))
    
    # 获取模型所在的设备（应该在GPU上）
    device = next(model.parameters()).device
    print(f"[INFO] 在设备 {device} 上计算FLOPs...")
    
    # 准备输入数据，确保所有tensor都在正确的设备上
    data_dict = {}
    for k, v in temp_data_dict.items():
        if isinstance(v, torch.Tensor):
            data_dict[k] = v.to(device)
        else:
            data_dict[k] = v
    
    # 处理label（与test_one_dataset中保持一致）
    if 'label' in data_dict:
        data_dict['label'] = torch.where(data_dict['label'] != 0, 1, 0)
    
    # 确保data_dict中所有tensor都在正确的设备上，包括if_boundary等
    for k, v in data_dict.items():
        if isinstance(v, torch.Tensor):
            data_dict[k] = v.to(device)
    
    # 添加if_boundary字段（如果不存在）
    if 'if_boundary' not in data_dict:
        batch_size = data_dict['image'].shape[0] if 'image' in data_dict else 2
        data_dict['if_boundary'] = torch.zeros(batch_size, dtype=torch.long, device=device)
    else:
        data_dict['if_boundary'] = data_dict['if_boundary'].to(device)
    
    # 创建包装器用于FLOPs计算
    # 只返回与输入有数据依赖的输出，避免tracer错误
    class ModelWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        
        def forward(self, x):
            # 调用模型获取输出
            pred_dict = self.m(x, inference=True)
            # 只返回与输入有数据依赖的主要输出（prob和cls）
            # 不返回loss等可能与输入无关的值
            return pred_dict['prob'], pred_dict['cls']
    
    wrapper = ModelWrapper(model)
    wrapper.eval()
    
    # 尝试使用FlopCountAnalysis计算FLOPs（fvcore支持GPU）
    try:
        print("[INFO] 使用FlopCountAnalysis计算FLOPs...")
        flops = FlopCountAnalysis(wrapper, (data_dict,)).total()
        # 由于使用了batch_size=2，需要除以2得到单帧FLOPs
        batch_size = data_dict['image'].shape[0] if 'image' in data_dict else 2
        flops_per_frame = flops / batch_size
        gflops_per_frame = flops_per_frame / 1e9
        print(f"[INFO] 计算成功: {gflops_per_frame:.4f} GFLOPs per frame")
        return gflops_per_frame
    except Exception as e:
        error_msg = str(e)
        print(f"[WARN] FlopCountAnalysis失败: {error_msg}")
        
        # 如果FlopCountAnalysis失败，尝试使用flop_count函数
        try:
            print("[INFO] 尝试使用flop_count函数计算FLOPs...")
            # 先进行一次前向传播确保模型可以正常运行
            with torch.no_grad():
                _ = wrapper(data_dict)
            
            # 尝试使用flop_count
            flops_dict, _ = flop_count(wrapper, (data_dict,))
            total_flops = sum(flops_dict.values())
            batch_size = data_dict['image'].shape[0] if 'image' in data_dict else 2
            flops_per_frame = total_flops / batch_size
            gflops_per_frame = flops_per_frame / 1e9
            print(f"[INFO] 使用flop_count成功计算FLOPs: {gflops_per_frame:.4f} GFLOPs")
            return gflops_per_frame
        except Exception as e2:
            print(f"[WARN] flop_count也失败: {e2}")
            print("[WARN] 无法使用fvcore计算FLOPs，可能需要手动计算或使用其他工具")
            import traceback
            traceback.print_exc()
            return float('nan')


def count_total_frames(model, test_data_loaders):
    """统计测试过程中的总帧数"""
    model.eval()
    total_frames = 0
    
    for dataset_name, loader in test_data_loaders.items():
        print(f"\n[INFO] 统计数据集 {dataset_name} 的帧数...")
        preds, labels, paths = test_one_dataset(model, loader)
        total_frames += len(labels)
        print(f"[INFO] 数据集 {dataset_name} 共有 {len(labels)} 帧")
    
    return total_frames


def save_complexity_csv(save_path, gflops_per_frame, total_frames, param_count):
    """保存复杂度统计结果到CSV文件"""
    with open(save_path, "w", newline="", encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(["计算复杂度(GFLOPs)", "帧数", "参数量"])
        w.writerow([
            f"{gflops_per_frame:.4f}" if not (isinstance(gflops_per_frame, float) and gflops_per_frame != gflops_per_frame) else "nan",
            total_frames,
            param_count
        ])
    print(f"[SAVE] 复杂度统计已保存到: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="计算模型推理的参数量和计算复杂度")
    parser.add_argument('--detector_path', type=str, required=True,
                        help='path to detector YAML file (config)')
    parser.add_argument("--test_dataset", nargs="+",
                        help="override test_dataset in YAML (one or more dataset names)")
    parser.add_argument('--weights_path', type=str, required=True,
                        help='path to model weights')
    parser.add_argument('--save_path', type=str, default="./complexity_stats.csv",
                        help='path to save complexity statistics CSV file')
    parser.add_argument('--skip_frame_count', action='store_true',
                        help='跳过帧数统计（默认会统计，使用此参数可跳过以节省时间）')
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

    # 计算参数量
    print("\n[INFO] ===== 计算模型参数量 =====")
    param_count = calculate_model_params(model)
    print(f"[INFO] Model parameters: {param_count / 1e6:.2f} M ({param_count:,})")

    # 计算单帧FLOPs（在GPU上计算）
    print("\n[INFO] ===== 计算单帧FLOPs =====")
    gflops_per_frame = calculate_single_frame_flops(model, config)
    if not (isinstance(gflops_per_frame, float) and gflops_per_frame != gflops_per_frame):
        print(f"[INFO] GFLOPs per frame: {gflops_per_frame:.4f}")
    else:
        print(f"[WARN] GFLOPs计算失败，结果为NaN")

    # 统计总帧数（默认统计）
    total_frames = 0
    if not args.skip_frame_count:
        print("\n[INFO] ===== 统计总帧数 =====")
        test_data_loaders = prepare_testing_data(config)
        total_frames = count_total_frames(model, test_data_loaders)
        print(f"[INFO] 总帧数: {total_frames:,}")
    else:
        print("\n[INFO] 跳过帧数统计（使用 --skip_frame_count 参数跳过）")

    # 保存结果到CSV
    print("\n[INFO] ===== 保存结果 =====")
    save_complexity_csv(args.save_path, gflops_per_frame, total_frames, param_count)
    
    # 打印汇总信息
    print("\n[INFO] ===== 汇总信息 =====")
    if not (isinstance(gflops_per_frame, float) and gflops_per_frame != gflops_per_frame):
        print(f"计算复杂度 (单帧GFLOPs): {gflops_per_frame:.4f}")
    else:
        print("计算复杂度 (单帧GFLOPs): NaN")
    if total_frames > 0:
        print(f"帧数: {total_frames:,}")
    else:
        print("帧数: 未统计 (使用 --skip_frame_count 跳过统计)")
    print(f"参数量: {param_count:,} ({param_count / 1e6:.2f} M)")
    print(f"结果已保存到: {args.save_path}")
    
    print("\n===> 复杂度计算完成!")


if __name__ == '__main__':
    main()

