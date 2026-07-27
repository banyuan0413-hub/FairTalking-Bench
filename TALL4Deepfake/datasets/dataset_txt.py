#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, argparse, csv, sys
from collections import defaultdict

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def strip_ext(name: str) -> str:
    name = str(name).strip()
    if name.lower().endswith(".mp4"):
        return name[:-4]
    return os.path.splitext(name)[0]  # 兜底

def normalize_basename(basename: str, label: int) -> str:
    """
    规则：
      - Label=1（fake）：先去扩展名，再遇到下划线 '_' 截断，保留前半段
      - Label=0（real）：去扩展名，不截断
    """
    base = strip_ext(basename)
    if int(label) == 1:
        return base.split("_", 1)[0]
    else:
        return base

def count_frames(folder: str) -> int:
    try:
        return sum(1 for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS))
    except Exception:
        return 0

def index_frame_roots(root: str, label: int):
    """
    为一个根目录建立索引：
      - key1: 目录名原样
      - key2: 对应 label 的 normalize_basename(目录名, label)
    有些 fake 目录名本身就带下划线，建两个 key 更稳。
    """
    index = defaultdict(list)  # key -> [(path, nframes)]
    if not os.path.isdir(root):
        return index

    for name in os.listdir(root):
        p = os.path.join(root, name)
        if not os.path.isdir(p):
            continue
        n = count_frames(p)
        if n <= 0:
            continue
        key_raw = name.strip()
        key_norm = normalize_basename(name, label)
        index[key_raw].append((p, n))
        if key_norm != key_raw:
            index[key_norm].append((p, n))
    return index

def pick_best(cands):
    """
    多个候选时的选择策略：
      - 优先帧数最多的（通常说明抽帧更完整）
      - 有需要可以改成其他策略
    """
    return sorted(cands, key=lambda x: x[1], reverse=True)[0]

def load_csv_rows(csv_path):
    rows = []
    with open(csv_path, "r", newline="") as f:
        # 支持逗号/制表符两种
        sample = f.read(2048)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
        reader = csv.DictReader(f, dialect=dialect)
        needed = {"basename", "Label"}
        if not needed.issubset(set(reader.fieldnames or [])):
            raise RuntimeError(f"{csv_path} 缺少必要列：{needed}；实际列：{reader.fieldnames}")
        for row in reader:
            rows.append(row)
    return rows

def rows_to_split(rows, fake_index, real_index, set_name, log_dir):
    matched, missed = [], []
    for r in rows:
        raw_base = str(r["basename"]).strip()
        try:
            label = int(r["Label"])
        except:
            # 有些 csv 里可能写成 "1.0"
            label = int(float(str(r["Label"]).strip()))
        key = normalize_basename(raw_base, label)
        if label == 1:
            idx = fake_index
        else:
            idx = real_index

        cands = idx.get(key) or idx.get(raw_base)
        if cands:
            p, n = pick_best(cands)
            matched.append((p, n, label, raw_base, key))
        else:
            missed.append((raw_base, label, key))

    # 写 miss 日志以便你排查
    os.makedirs(log_dir, exist_ok=True)
    miss_path = os.path.join(log_dir, f"{set_name}_missed.txt")
    with open(miss_path, "w") as f:
        for raw_base, label, key in missed:
            f.write(f"{raw_base}\t{label}\t{key}\n")

    return matched, missed

def write_split(matched, out_path, base_prefix):
    """
    输出四列格式: path  start_frame  end_frame  label
    """
    with open(out_path, "w") as f:
        for p, n, label, raw_base, key in matched:
            # 计算相对路径
            rel_path = os.path.relpath(p, base_prefix)
            # 起始帧始终写 1
            start_frame = 1
            # 结束帧为该目录帧总数
            end_frame = n
            f.write(f"{rel_path} {start_frame} {end_frame} {label}\n")
    print(f"写入 {out_path}: {len(matched)} 行")

def main():
    ap = argparse.ArgumentParser()
    # 帧目录（注意：这俩是“每个样本是一个子文件夹，里面全是帧”的结构）
    ap.add_argument("--fake_frames_root", default="./datasets/DeepDiffusion/AniPortrait/images")
    ap.add_argument("--real_frames_root", default="./datasets/DeepDiffusion/Real/images")

    # 三个 csv（含 basename、Label 等列）
    ap.add_argument("--train_csv", default="./datasets/train_set2.csv")
    ap.add_argument("--val_csv",   default="./datasets/val_set2.csv")
    ap.add_argument("--test_csv",  default="./datasets/test_set2.csv")

    # 输出目录（用于放三份 split 和 miss 日志）
    ap.add_argument("--out_dir",   default="./datasets/AniPortrait_lists")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("== 建立帧目录索引（fake） ==")
    fake_index = index_frame_roots(args.fake_frames_root, label=1)
    print(f"fake 可匹配键数：{len(fake_index)}")

    print("== 建立帧目录索引（real） ==")
    real_index = index_frame_roots(args.real_frames_root, label=0)
    print(f"real 可匹配键数：{len(real_index)}")

    # 读三个 csv
    print("== 读取 CSV ==")
    train_rows = load_csv_rows(args.train_csv)
    val_rows   = load_csv_rows(args.val_csv)
    test_rows  = load_csv_rows(args.test_csv)

    # 逐份集匹配
    print("== 生成 splits ==")
    train_matched, train_missed = rows_to_split(train_rows, fake_index, real_index, "train", args.out_dir)
    val_matched,   val_missed   = rows_to_split(val_rows,   fake_index, real_index, "val",   args.out_dir)
    test_matched,  test_missed  = rows_to_split(test_rows,  fake_index, real_index, "test",  args.out_dir)

    base_prefix = "./datasets/DeepDiffusion"
    
    # 写出 split
    write_split(train_matched, os.path.join(args.out_dir, "train_split.txt"), base_prefix)
    write_split(val_matched,   os.path.join(args.out_dir, "val_split.txt"), base_prefix)
    write_split(test_matched,  os.path.join(args.out_dir, "test_split.txt"), base_prefix)

    # 总结 miss 情况
    total_miss = len(train_missed) + len(val_missed) + len(test_missed)
    print("\n== 匹配结果汇总 ==")
    print(f"train: 命中 {len(train_matched)}，未匹配 {len(train_missed)}（详见 train_missed.txt）")
    print(f"val:   命中 {len(val_matched)}，未匹配 {len(val_missed)}（详见 val_missed.txt）")
    print(f"test:  命中 {len(test_matched)}，未匹配 {len(test_missed)}（详见 test_missed.txt）")
    if total_miss > 0:
        print(f"⚠️ 有 {total_miss} 个样本未能在帧目录中找到对应子文件夹，请对照 *_missed.txt 排查：")
        print("   - 是否 fake 名需要额外的清洗规则（再多截一层下划线？）")
        print("   - 是否真实目录名和 csv 的 basename 存在前后缀差异")
        print("   - 帧目录是否确实存在或为空")

if __name__ == "__main__":
    main()
