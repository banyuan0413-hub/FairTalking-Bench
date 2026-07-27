#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, argparse, csv, glob
from collections import defaultdict, Counter

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".mpg", ".mpeg", ".m4v")

def strip_ext(name: str) -> str:
    base = os.path.basename(str(name).strip())
    return base[:base.rfind(".")] if "." in base else base

def normalize_basename_for_csv(name: str, label: int) -> str:
    """
    你的规则：
      - Label=0 (real): 去扩展名
      - Label=1 (fake): 去扩展名；仅当存在下划线时才在第一个'_'处截断（没有下划线不截）
    """
    base = strip_ext(name)
    if int(label) == 1 and "_" in base:
        return base.split("_", 1)[0]
    return base

def read_csv_rows(path):
    with open(path, "r", newline="") as f:
        sample = f.read(2048); f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
        except Exception:
            dialect = csv.excel
        reader = csv.DictReader(f, dialect=dialect)
        rows = [r for r in reader]
    need = {"basename","Label"}
    if not rows or not need.issubset(set(rows[0].keys())):
        raise RuntimeError(f"{path} 缺少列 {need}；实际列：{rows[0].keys() if rows else '[]'}")
    return rows

def build_key(label: int, path_or_name: str) -> str:
    """生成用于索引/匹配的标准化 key（小写以忽略大小写差异）。"""
    return normalize_basename_for_csv(path_or_name, label).lower()

def scan_all_videos(root: str, real_dir_name="Real"):
    """
    扫描 DeepDiffusion/<subdir>/** 下所有视频：
      - Real 子目录 -> label=0
      - 其他子目录 -> label=1
    返回：
      idx[label][key] -> [abs_paths...]   （key 为标准化 basename）
      counts[topdir]  -> 计数（用于诊断）
    """
    idx = {0: defaultdict(list), 1: defaultdict(list)}
    counts = Counter()

    for top in sorted(os.listdir(root)):
        top_path = os.path.join(root, top)
        if not os.path.isdir(top_path): 
            continue
        label = 0 if top == real_dir_name else 1
        for p in glob.glob(os.path.join(top_path, "**/*"), recursive=True):
            if os.path.isfile(p) and p.lower().endswith(tuple(ext.lower() for ext in VIDEO_EXTS)):
                k = build_key(label, p)
                idx[label][k].append(p)
                counts[top] += 1
    return idx, counts

def expand_rows(csv_rows, label_fixed: int, idx, data_dir, dedup_set, out_list):
    """
    将 CSV 中的每一行扩展为“该 key 下的所有视频”。
    - label_fixed: 此 split 行的标签（从 CSV 的 Label 读取）
    - idx: scan_all_videos 构建的索引
    - data_dir: 相对路径根
    - dedup_set: 全局去重集合（(rel,label)）
    - out_list: 输出容器（list of (rel,label)）
    """
    missed = []
    for r in csv_rows:
        # CSV 中的 Label 我们仍然以行为准（若你希望强制以 label_fixed 为准也行）
        try:
            lbl = int(float(str(r["Label"]).strip()))
        except:
            lbl = label_fixed
        base = str(r["basename"]).strip()
        key = build_key(lbl, base)

        cands = idx[lbl].get(key, [])
        if not cands:
            missed.append((base, lbl, key))
            continue

        for abspath in cands:
            rel = os.path.relpath(abspath, data_dir)
            tup = (rel, lbl)
            if tup not in dedup_set:
                dedup_set.add(tup)
                out_list.append(tup)
    return missed

def write_list(rows, out_path):
    rows = sorted(set(rows))
    with open(out_path, "w") as f:
        for rel, label in rows:
            f.write(f"{rel} {label}\n")
    print(f"Wrote {out_path}: {len(rows)}")
    return rows

def topdir_dist(rows):
    c = Counter()
    for rel, _ in rows:
        top = rel.split(os.sep)[0]
        c[top] += 1
    return c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deepdiff_root", default="./datasets/DeepDiffusion")
    ap.add_argument("--data_dir",      default="./datasets/DeepDiffusion",
                    help="清单里使用的相对根；训练/评测时 --data_dir 要与此一致")
    ap.add_argument("--train_csv", default="./datasets/train_set2.csv")
    ap.add_argument("--val_csv",   default="./datasets/val_set2.csv")
    ap.add_argument("--test_csv",  default="./datasets/test_set2.csv")
    ap.add_argument("--out_dir",   default="./datasets/Deepdiffusion_video_list")
    ap.add_argument("--real_dir_name", default="Real")
    args = ap.parse_args()

    # 1) 扫全库，建索引
    print("== 扫描 DeepDiffusion 并建索引（Real=0，其它=1）==")
    idx, counts = scan_all_videos(args.deepdiff_root, real_dir_name=args.real_dir_name)
    for top in sorted(counts):
        print(f"  {top}: {counts[top]}")

    # 2) 读 CSV（只作为“索引/分配 split”）
    print("\n== 读取 CSV ==")
    tr = read_csv_rows(args.train_csv)
    va = read_csv_rows(args.val_csv)
    te = read_csv_rows(args.test_csv)
    print(f"CSV 行数：train={len(tr)}  val={len(va)}  test={len(te)}")

    # 3) 扩展匹配：每行 → 所有同 key 的视频
    os.makedirs(args.out_dir, exist_ok=True)
    dedup = set()
    train_rows, val_rows, test_rows = [], [], []

    miss_tr = expand_rows(tr, None, idx, args.data_dir, dedup, train_rows)
    miss_va = expand_rows(va, None, idx, args.data_dir, dedup, val_rows)
    miss_te = expand_rows(te, None, idx, args.data_dir, dedup, test_rows)

    # 4) 写文件
    print("\n== 写出清单（视频模式：两列） ==")
    train_rows = write_list(train_rows, os.path.join(args.out_dir, "train_split.txt"))
    val_rows   = write_list(val_rows,   os.path.join(args.out_dir, "val_split.txt"))
    test_rows  = write_list(test_rows,  os.path.join(args.out_dir, "test_split.txt"))

    # 5) 诊断统计：确保不仅有 AniPortrait/Real
    print("\n== 按顶层子目录分布 ==")
    for name, rows in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        dist = topdir_dist(rows)
        print(f"{name}: " + ", ".join(f"{k}:{dist[k]}" for k in sorted(dist)) if dist else f"{name}: (empty)")

    # 6) 写 miss 日志
    def dump_miss(miss, name):
        miss_path = os.path.join(args.out_dir, f"{name}_missed.txt")
        with open(miss_path, "w") as f:
            for base, lbl, key in miss:
                f.write(f"{base}\t{lbl}\t{key}\n")
        print(f"{name} 未匹配：{len(miss)}（详见 {miss_path}）")
    print("\n== 未匹配（按键未找到任何视频） ==")
    dump_miss(miss_tr, "train"); dump_miss(miss_va, "val"); dump_miss(miss_te, "test")

if __name__ == "__main__":
    main()
