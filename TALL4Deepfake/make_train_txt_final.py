#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
从子集 CSV (含列 'basename') 匹配原始 train.txt

匹配/扩展规则：
1) 取 train.txt 每行路径的最后一段 name_full = basename(path)
2) 生成 name_key = name_full 去掉最后一个下划线及其之后 (rsplit('_', 1)[0])
3) 若 CSV 的 basename 命中某个 name_full，则只输出该精确行（不扩展）
4) 否则若命中某个 name_key，则扩展输出该 key 下的所有原始行（例如 Fake 的 8 个后缀）
5) 保序去重（同一原始行仅写一次）

输出：与 CSV 同名的 .txt，内容为原始 train.txt 中匹配到的整行
"""

import os
import argparse
import pandas as pd

def parse_args():
    ap = argparse.ArgumentParser(description="Match CSV subset to original train.txt by basename/key, with key-expansion.")
    ap.add_argument("--train_txt", required=True, help="原始 train.txt 路径")
    ap.add_argument("--csv", required=True, help="子集 CSV 路径（含列 'basename'）")
    ap.add_argument("--basename_col", default="basename", help="CSV 中 basename 列名（默认 'basename'）")
    ap.add_argument("--output_txt", default=None, help="输出 txt 路径（默认与 CSV 同目录同名 .txt）")
    return ap.parse_args()

def last_segment(path: str) -> str:
    return os.path.basename(path.rstrip("/"))

def strip_last_underscore(name: str) -> str:
    return name.rsplit("_", 1)[0] if "_" in name else name

def main():
    args = parse_args()

    # 读取 CSV 子集
    df = pd.read_csv(args.csv, sep=None, engine="python")
    if args.basename_col not in df.columns:
        raise ValueError(f"CSV 不含列 '{args.basename_col}'，实际列有：{list(df.columns)}")

    # 输出文件名
    if args.output_txt is None:
        csv_dir = os.path.dirname(os.path.abspath(args.csv))
        csv_stem = os.path.splitext(os.path.basename(args.csv))[0]
        out_path = os.path.join(csv_dir, f"{csv_stem}.txt")
    else:
        out_path = args.output_txt

    # 读取 train.txt 原始行
    with open(args.train_txt, "r", encoding="utf-8") as f:
        raw_lines = [ln.rstrip("\n") for ln in f if ln.strip()]

    # 索引：name_full -> [lines...]，name_key -> [lines...]
    index_full = {}  # 精确名（最后一段完整）
    index_key  = {}  # 去掉最后一个下划线后的键（用于扩展）
    for ln in raw_lines:
        first_token = ln.strip().split()[0]
        name_full = last_segment(first_token)
        name_key = strip_last_underscore(name_full)
        index_full.setdefault(name_full, []).append(ln)
        index_key.setdefault(name_key, []).append(ln)

    picked_lines = []
    unmatched = []
    used_ids = set()

    for _, row in df.iterrows():
        bname = str(row[args.basename_col]).strip()

        exact = index_full.get(bname, [])
        if exact:
            # 命中精确名：只输出精确对应的行（不做 key 扩展）
            for ln in exact:
                if ln not in used_ids:
                    picked_lines.append(ln)
                    used_ids.add(ln)
            continue

        # 未命中精确名，则尝试 key 扩展
        key_group = index_key.get(bname, [])
        if key_group:
            # 扩展：该 key 下的全部候选行（例如 Fake 的 8 个后缀）
            for ln in key_group:
                if ln not in used_ids:
                    picked_lines.append(ln)
                    used_ids.add(ln)
        else:
            unmatched.append(bname)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for ln in picked_lines:
            f.write(ln + "\n")

    print(f"已写出匹配结果：{out_path}")
    print(f"共写出 {len(picked_lines)} 条（全局去重后）。CSV 行数：{len(df)}。")
    if unmatched:
        print("未匹配到的 basename（可能命名不一致，或该 key 在 train.txt 中不存在）：")
        for x in unmatched[:50]:
            print("  -", x)
        if len(unmatched) > 50:
            print(f"  ... 以及 {len(unmatched)-50} 个更多")

if __name__ == "__main__":
    main()
