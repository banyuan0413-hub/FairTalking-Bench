#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
from pathlib import Path
from datetime import datetime

# ==== 配置（按你的路径）====
base_dir = Path("./datasets")
map_csv  = base_dir / "Datasets_all_labels_rename.csv"
targets  = [
    base_dir / "test_set2.csv",
    base_dir / "val_set2.csv",
    base_dir / "train_set2.csv",
]

# ==== 读取映射表 ====
# 需要至少有两列: basename_old, basename
mapping = pd.read_csv(map_csv, dtype=str)
# 清理空白
mapping["basename_old"] = mapping["basename_old"].str.strip()
mapping["basename"]     = mapping["basename"].str.strip()

# 检查重复键
dup_keys = mapping["basename_old"][mapping["basename_old"].duplicated(keep=False)]
if not dup_keys.empty:
    print("⚠️ 映射表中存在重复的 basename_old 键（只取第一次出现的映射，其余忽略）：")
    print(dup_keys.unique())
    # 去重，仅保留第一条
    mapping = mapping.drop_duplicates(subset=["basename_old"], keep="first")

# 只保留映射需要的两列
mapping_small = mapping[["basename_old", "basename"]].copy()

ts = datetime.now().strftime("%Y%m%d_%H%M%S")

for csv_path in targets:
    print(f"\n=== 处理: {csv_path} ===")
    df = pd.read_csv(csv_path, dtype=str)
    # 统一去空白
    if "basename" not in df.columns:
        raise ValueError(f"{csv_path} 不存在列 'basename'")

    df["basename"] = df["basename"].astype(str).str.strip()

    # 重命名当前的 basename -> basename_old
    if "basename_old" in df.columns:
        # 若已存在 basename_old，先备份列名以免冲突
        df = df.rename(columns={"basename_old": "basename_old_original"})
        print("⚠️ 发现已有 'basename_old' 列，已临时重命名为 'basename_old_original' 以避免冲突。")

    df = df.rename(columns={"basename": "basename_old"})

    # 统计将要匹配的键
    n_total = len(df)
    n_unique_keys = df["basename_old"].nunique()
    print(f"行数: {n_total}, 唯一 basename_old 键数: {n_unique_keys}")

    # 连接：用 df.basename_old 去匹配 mapping.basename_old，拿到新的 basename
    merged = df.merge(mapping_small, on="basename_old", how="left", validate="m:1")

    n_matched = merged["basename"].notna().sum()
    n_unmatched = n_total - n_matched
    match_ratio = n_matched / n_total if n_total else 1.0
    print(f"匹配成功: {n_matched} 行（{match_ratio:.2%}），未匹配: {n_unmatched} 行")

    if n_unmatched > 0:
        # 打印前若干未匹配样例，方便排查
        examples = merged.loc[merged["basename"].isna(), "basename_old"].head(10).tolist()
        print("❗ 未匹配的 basename_old 示例（最多10条）：", examples)

    # 重新组织列顺序：把新 'basename' 放最前，然后是 'basename_old'，其余保持原相对顺序
    original_cols = list(df.columns)  # 此时 df 的第一列已是 basename_old（重命名后）
    # 合并后新增了 'basename'，还有可能存在 'basename_old_original'
    cols = merged.columns.tolist()

    # 想要的顺序
    desired = []
    # 1) 新名 basename
    desired.append("basename")
    # 2) 旧名 basename_old
    desired.append("basename_old")
    # 3) 其余列，按原顺序（但去掉已经放过的）
    for c in original_cols:
        if c not in desired:
            desired.append(c)
    # 4) 最后把任何剩余的新列（如 basename_old_original）附上
    for c in cols:
        if c not in desired:
            desired.append(c)

    merged = merged.reindex(columns=desired)

    # 备份原文件
    bak_path = csv_path.with_suffix(f".bak_{ts}.csv")
    Path(csv_path).rename(bak_path)
    print(f"已备份为: {bak_path.name}")

    # 保存新文件（覆盖原路径）
    merged.to_csv(csv_path, index=False)
    print(f"已写回: {csv_path.name}")

print("\n✅ 全部处理完成。")
