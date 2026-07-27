#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from pathlib import Path
from collections import defaultdict
import pandas as pd

# ======== 路径配置 ========
DATASET_ROOT = Path("./datasets/DeepDiffusion")
SPLIT_CSVS = {
    "train": Path("./datasets/train_set2.csv"),
    "val":   Path("./datasets/val_set2.csv"),
    "test":  Path("./datasets/test_set2.csv"),
}
OUTPUT_ROOT = Path("./datasets")

REAL_NAME = "Real"
IMAGES_DIRNAME = "images"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# ---------- 小工具 ----------
def ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)
def safe_lower(s): return s.lower() if isinstance(s, str) else s

def cut_to_token(name: str, token: str) -> str:
    """
    把 name 裁剪到 token(含) 为止；大小写不敏感。
    例如: "2959_Real_HDTF" + "_real" -> "2959_Real"
         "2962_Fake_Float" + "_fake" -> "2962_Fake"
    若未包含 token，则原样返回。
    """
    low = name.lower()
    t = token.lower()
    pos = low.find(t)
    if pos >= 0:
        return name[:pos + len(token)]
    return name

def norm_key_from_dirname(dirname: str) -> str:
    """从样本目录名生成归一化键：剪到 _Real 或 _Fake（若存在），再 lower。"""
    if "_real" in dirname.lower():
        base = cut_to_token(dirname, "_Real")
    elif "_fake" in dirname.lower():
        base = cut_to_token(dirname, "_Fake")
    else:
        base = dirname
    return base.lower()

def norm_key_from_basename(basename: str) -> str:
    """从 CSV 的 basename 生成归一化键：若含 _Real/_Fake 则剪到该处；再 lower。"""
    b = basename.strip()
    bl = b.lower()
    if "_real" in bl:
        b = cut_to_token(b, "_Real")
    elif "_fake" in bl:
        b = cut_to_token(b, "_Fake")
    # 否则原样
    return b.lower()

def list_methods(dataset_root: Path):
    methods = [p.name for p in dataset_root.iterdir() if p.is_dir() and not p.name.startswith(".")]
    methods = sorted(set(methods), key=lambda x: (0 if x == REAL_NAME else 1, x.lower()))
    return methods

def index_method(dataset_root: Path, method: str):
    """
    为某个方法在 images 下建立索引：norm_key -> 真实目录名。
    同一个 norm_key 若有冲突，保留第一条并提示。
    """
    images_root = dataset_root / method / IMAGES_DIRNAME
    idx = {}
    if images_root.is_dir():
        for p in images_root.iterdir():
            if p.is_dir():
                key = norm_key_from_dirname(p.name)
                if key not in idx:
                    idx[key] = p.name
    return images_root, idx

def count_frames(dir_path: Path) -> int:
    if not dir_path.is_dir(): return 0
    n = 0
    for name in os.listdir(dir_path):
        if os.path.splitext(name)[1].lower() in IMG_EXTS:
            n += 1
    return n

def load_split(csv_path: Path):
    df = pd.read_csv(csv_path, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    if "basename" not in df.columns:
        raise ValueError(f"{csv_path} 缺少 'basename' 列")
    df["basename"] = df["basename"].astype(str).str.strip()
    # 仅保留我们要用的列
    return df[["basename"]].copy()

def row_type(basename: str) -> str:
    """
    判定该行是 real 还是 fake：
    - 若 basename 含 _Real -> real
    - 若 basename 含 _Fake -> fake
    - 否则默认 fake（你的规则：非 Real 都算 1）
    """
    bl = basename.lower()
    if "_real" in bl: return "real"
    if "_fake" in bl: return "fake"
    return "fake"

# ---------- 生成核心 ----------
def build_lines_for_method(dataset_root: Path, method: str, split_df: pd.DataFrame):
    """
    为某个 fake 方法（或 Real）构建 split 的行：
      - 只用 real 行去匹配 Real
      - 只用 fake 行去匹配该 fake
    """
    fake_root, fake_idx = index_method(dataset_root, method)
    real_root, real_idx = index_method(dataset_root, REAL_NAME)

    lines = []
    stats = defaultdict(int)
    miss = {"real": [], "fake": []}

    # Real 部分（label=0）
    real_rows = split_df[split_df["basename"].apply(lambda x: row_type(x) == "real")]
    for _, r in real_rows.iterrows():
        key = norm_key_from_basename(r["basename"])
        # 只接受 _real 的键
        if not key.endswith("_real"):
            # 万一写成 2959 或别的，补一个 _real 尝试
            key_try = (r["basename"].strip() + "_Real").lower()
        else:
            key_try = key
        hit = real_idx.get(key_try)
        if hit is None:
            stats["real_not_found"] += 1
            if len(miss["real"]) < 10: miss["real"].append(r["basename"])
            continue
        dir_path = real_root / hit
        n = count_frames(dir_path)
        if n <= 0:
            stats["real_empty"] += 1
            continue
        lines.append(f"{dir_path.as_posix()} 1 {n} 0")
        stats["real_ok"] += 1

    # Fake 部分（label=1）
    if method != REAL_NAME:
        fake_rows = split_df[split_df["basename"].apply(lambda x: row_type(x) == "fake")]
        for _, r in fake_rows.iterrows():
            key = norm_key_from_basename(r["basename"])
            # 只接受 _fake 的键
            if not key.endswith("_fake"):
                key_try = (r["basename"].strip() + "_Fake").lower()
            else:
                key_try = key
            hit = fake_idx.get(key_try)
            if hit is None:
                stats["fake_not_found"] += 1
                if len(miss["fake"]) < 10: miss["fake"].append(r["basename"])
                continue
            dir_path = fake_root / hit
            n = count_frames(dir_path)
            if n <= 0:
                stats["fake_empty"] += 1
                continue
            lines.append(f"{dir_path.as_posix()} 1 {n} 1")
            stats["fake_ok"] += 1

    return lines, stats, miss

def write_lines(out_path: Path, lines):
    ensure_dir(out_path.parent)
    with open(out_path, "w", encoding="utf-8") as f:
        for ln in lines:
            f.write(ln + "\n")

def main():
    methods = list_methods(DATASET_ROOT)
    if REAL_NAME not in methods:
        raise FileNotFoundError(f"未发现 {REAL_NAME} 目录：{DATASET_ROOT/REAL_NAME}")
    fake_methods = [m for m in methods if m != REAL_NAME]

    # 读取划分（只用 basename）
    splits = {name: load_split(p) for name, p in SPLIT_CSVS.items()}

    # == 每个 fake（含 Real） ==
    for method in fake_methods:
        print(f"\n==== 处理方法：{method}（含 Real）====")
        for split_name, df in splits.items():
            lines, stats, miss = build_lines_for_method(DATASET_ROOT, method, df)
            out_path = OUTPUT_ROOT / method / f"{split_name}.txt"
            write_lines(out_path, lines)
            print(f"[{method}] 写入 {split_name}.txt -> {out_path}，条目数：{len(lines)}")
            print(f"  统计：{dict(stats)}")
            if miss["real"]:
                print(f"  未找到的 Real 样本(前10): {miss['real']}")
            if miss["fake"]:
                print(f"  未找到的 {method} 样本(前10): {miss['fake']}")

    # == DeepDiffusion 聚合（所有 fake + Real） ==
    print("\n==== 生成 DeepDiffusion 聚合版（所有 fake + Real）====")
    deep_dir = OUTPUT_ROOT / "DeepDiffusion"
    for split_name, df in splits.items():
        # Real
        real_lines, _, _ = build_lines_for_method(DATASET_ROOT, REAL_NAME, df)
        seen = set()
        all_lines = []
        for ln in real_lines:
            p = ln.split(" 1 ", 1)[0]
            if p not in seen:
                seen.add(p); all_lines.append(ln)

        # 所有 fake
        for method in fake_methods:
            lines, _, _ = build_lines_for_method(DATASET_ROOT, method, df)
            for ln in lines:
                p = ln.split(" 1 ", 1)[0]
                if p not in seen:
                    seen.add(p); all_lines.append(ln)

        out_path = deep_dir / f"{split_name}.txt"
        write_lines(out_path, all_lines)
        print(f"[DeepDiffusion] 写入 {split_name}.txt -> {out_path}，条目数：{len(all_lines)}")

if __name__ == "__main__":
    main()
