#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LOGO（Leave-One-Generator-Out）划分脚本
- 同时处理 train / val / test 三个文件
- 每折输出：
  fold_<GEN>_train.txt（从 train 排除该生成器）
  fold_<GEN>_val.txt  （默认只保留该生成器，可切换模式）
  fold_<GEN>_test.txt （只保留该生成器）
- 不改动每行原始格式
--val_mode leftout_only：验证集只保留被留出方法（与测试集分布一致，便于“域外早停”）

若你想让验证集与训练同分布（排除被留出方法），用：
--val_mode exclude_leftout

"""

"""

--train_txt ./train.txt 
--val_txt ./val.txt 
--test_txt ./test.txt 
--out_dir   ./method_shift 
--val_mode  leftout_only --test_mode leftout_only
"""

import os
import argparse
from pathlib import Path
from collections import defaultdict

# 你项目里的 8 种伪造方法
CANONICAL_GENS = [
    "AniPortrait", "Ditto", "EDTalk", "Float", "Hallo", "JoyVASA", "SadTalk", "Sonic"
]
REAL_NAME = "Real"

# 常见大小写/写法归一
NORM_MAP = {
    "aniportrait": "AniPortrait",
    "ditto": "Ditto",
    "edtalk": "EDTalk",
    "float": "Float",
    "hallo": "Hallo",
    "joyvasa": "JoyVASA",   # 兼容 Joyvasa/JoyVASA
    "sadtalk": "SadTalk",
    "sonic": "Sonic",
    "real": REAL_NAME,
}

def normalize_gen_from_path(path: str) -> str:
    """
    从形如 .../DeepDiffusion/<GEN>/images/... 的路径中解析 <GEN>
    若找不到，回退到在整条路径中做关键字匹配。
    """
    parts = Path(path).as_posix().split("/")
    gen = None
    # 先按 DeepDiffusion 的下一级目录取生成器
    try:
        idx = [p.lower() for p in parts].index("deepdiffusion")
        if idx + 1 < len(parts):
            gen = parts[idx + 1]
    except ValueError:
        pass

    # 回退：全路径关键字搜索
    if not gen:
        low = path.lower()
        for key in list(NORM_MAP.keys()) + [g.lower() for g in CANONICAL_GENS] + [REAL_NAME.lower()]:
            if key in low:
                gen = key
                break

    if not gen:
        raise ValueError(f"无法从路径中解析生成器: {path}")

    gen_norm = NORM_MAP.get(gen.lower(), gen)

    # 与规范列表对齐（不区分大小写）
    for g in CANONICAL_GENS + [REAL_NAME]:
        if gen_norm.lower() == g.lower():
            return g
    # 进一步做包含/近似匹配
    for g in CANONICAL_GENS + [REAL_NAME]:
        if g.lower() in gen_norm.lower() or gen_norm.lower() in g.lower():
            return g

    raise ValueError(f"未知生成器名（无法规范化）: {gen_norm} | 原路径: {path}")

def read_nonempty_lines(p):
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        return [ln.rstrip("\n") for ln in f if ln.strip()]

def filter_by_gen(lines, target_gen, mode):
    """
    从给定 lines 中按生成器过滤
    mode:
      - 'leftout_only'  : 只保留 target_gen
      - 'exclude_leftout': 排除 target_gen（保留其他生成器 + Real）
    """
    out = []
    for ln in lines:
        path = ln.split(" ", 1)[0]
        g = normalize_gen_from_path(path)
        if mode == "leftout_only":
            if g == target_gen:
                out.append(ln)
        elif mode == "exclude_leftout":
            if g != target_gen:
                out.append(ln)
        else:
            raise ValueError(f"未知 val/test 过滤模式: {mode}")
    return out

def main():
    ap = argparse.ArgumentParser(description="LOGO 划分（同时处理 train/val/test）")
    ap.add_argument("--train_txt", required=True, help="原始 train.txt 路径")
    ap.add_argument("--val_txt",   required=True, help="原始 val.txt 路径（将按模式过滤）")
    ap.add_argument("--test_txt",  required=True, help="原始 test.txt 路径（将按模式过滤）")
    ap.add_argument("--out_dir",   default="./method_shift",
                    help="输出目录")
    ap.add_argument("--val_mode",  choices=["leftout_only", "exclude_leftout"],
                    default="leftout_only",
                    help="验证集过滤策略：'leftout_only'=只保留被留出方法；'exclude_leftout'=排除被留出方法")
    ap.add_argument("--test_mode", choices=["leftout_only", "exclude_leftout"],
                    default="leftout_only",
                    help="测试集过滤策略，通常为 'leftout_only'")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    train_lines = read_nonempty_lines(args.train_txt)
    val_lines   = read_nonempty_lines(args.val_txt)
    test_lines  = read_nonempty_lines(args.test_txt)

    # 预先把 train 按生成器分桶（加速）
    gen_to_train = defaultdict(list)
    for ln in train_lines:
        path = ln.split(" ", 1)[0]
        g = normalize_gen_from_path(path)
        gen_to_train[g].append(ln)

    # 逐个生成器做一折
    for leftout in CANONICAL_GENS:
        # 训练：排除 leftout（保留 Real + 其他方法）
        fold_train = []
        for g, lst in gen_to_train.items():
            if g != leftout:
                fold_train.extend(lst)

        # 验证/测试：由参数决定（默认只保留 leftout）
        fold_val  = filter_by_gen(val_lines,  leftout, args.val_mode)
        fold_test = filter_by_gen(test_lines, leftout, args.test_mode)

        # 写文件
        p_train = os.path.join(args.out_dir, f"{leftout}_train.txt")
        p_val   = os.path.join(args.out_dir, f"{leftout}_val.txt")
        p_test  = os.path.join(args.out_dir, f"{leftout}_test.txt")

        with open(p_train, "w", encoding="utf-8") as f:
            f.write("\n".join(fold_train) + ("\n" if fold_train else ""))
        with open(p_val, "w", encoding="utf-8") as f:
            f.write("\n".join(fold_val) + ("\n" if fold_val else ""))
        with open(p_test, "w", encoding="utf-8") as f:
            f.write("\n".join(fold_test) + ("\n" if fold_test else ""))

        # 统计信息
        def count_by_gen(lines):
            c = defaultdict(int)
            for ln in lines:
                p = ln.split(" ", 1)[0]
                c[normalize_gen_from_path(p)] += 1
            return dict(sorted(c.items()))

        print(f"\n===== fold: {leftout} =====")
        print(f"Train: {len(fold_train)} | per-gen: {count_by_gen(fold_train)}")
        print(f"Val  : {len(fold_val)}   | per-gen: {count_by_gen(fold_val)}")
        print(f"Test : {len(fold_test)}  | per-gen: {count_by_gen(fold_test)}")
        print(f"--> 写入：\n  {p_train}\n  {p_val}\n  {p_test}")

if __name__ == "__main__":
    main()
