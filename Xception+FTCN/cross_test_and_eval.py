#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
一键交叉测试 + 评估 + 汇总（显式权重列表版，含热力图/透视表）

示例：
OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=6 \
python3 cross_test_and_eval_from_list.py \
  --detector_yml ./training/config/detector/xception.yaml \
  --results_root ./training \
  --testpy training/test_single.py \
  --model_name xception \
  --weights_file ./weights.txt \
  --summary_csv ./training/cross_summary.csv \
  --gens AniPortrait Ditto EDTalk Float Hallo Joyvasa SadTalk Sonic \
  --heatmap_metrics auc t1
"""

import os
import sys
import glob
import argparse
import subprocess
from datetime import datetime
from typing import List, Tuple
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score

# ==== 确保无显示环境可绘图 ====
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_GENERATORS = [
    "AniPortrait", "Ditto", "EDTalk", "Float",
    "Hallo", "Joyvasa", "SadTalk", "Sonic",
]

def parse_train_gen_from_weight_path(p: str) -> str:
    norm = os.path.normpath(p)
    parts = norm.split(os.sep)
    if len(parts) >= 3 and parts[-1].lower() == "ckpt_best.pth":
        maybe_gen = parts[-2]
        maybe_test = parts[-3].lower()
        if maybe_test == "test" and maybe_gen not in ("", "."):
            return maybe_gen
    if len(parts) >= 2:
        return parts[-2]
    return "UNKNOWN"

def tpr_at_fpr(fpr, tpr, target):
    if target <= fpr[0]:  return tpr[0]
    if target >= fpr[-1]: return tpr[-1]
    return float(np.interp(target, fpr, tpr))

def compute_metrics_from_csv(csv_path: str):
    df = pd.read_csv(csv_path)
    y_true = df["label"].values
    y_score = df["fake_probability"].values
    auc = float(roc_auc_score(y_true, y_score))
    fpr, tpr, _ = roc_curve(y_true, y_score)
    T1   = tpr_at_fpr(fpr, tpr, 0.01)
    T0_1 = tpr_at_fpr(fpr, tpr, 0.001)
    fnr = 1.0 - tpr
    EER = float(fpr[np.nanargmin(np.abs(fnr - fpr))])
    acc = None
    if "prediction" in df.columns:
        acc = float(accuracy_score(y_true, df["prediction"].values))
    return {"auc": auc, "t1": T1, "t0_1": T0_1, "eer": EER, "acc": acc, "n": int(len(df))}

def newest(path_list: List[str]) -> str:
    return max(path_list, key=lambda p: os.path.getmtime(p)) if path_list else None

def expected_csv_path(results_root: str, train_gen: str, test_gen: str) -> str:
    """
    与 test_single.py 的保存规则一致：
    {results_root}/result_single_method/{train_gen}_Predict_{test_gen}.csv
    """
    base_dir = os.path.join(results_root)
    return os.path.join(base_dir, f"{train_gen}_Predict_{test_gen}.csv")

def wait_for_csv(path: str, timeout_sec: int = 300, poll_interval: float = 2.0) -> bool:
    """
    轮询等待 CSV 出现。出现返回 True；超时返回 False。
    """
    import time
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        if os.path.exists(path):
            return True
        time.sleep(poll_interval)
    return False


def run_one_test(testpy: str, detector_yml: str, test_gen: str, weight_path: str, extra_env=None) -> bool:
    cmd = [
        sys.executable, testpy,
        "--detector_path", detector_yml,
        "--test_dataset", test_gen,
        "--weights_path", weight_path,
    ]
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    print(">>> RUN:", " ".join(cmd))
    res = subprocess.run(cmd, env=env, stdout=sys.stdout, stderr=sys.stderr)
    return res.returncode == 0

def load_weight_paths(weights_file: str, cli_weights: List[str]) -> List[str]:
    paths = []
    if weights_file:
        with open(weights_file, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip().strip('"').strip("'")
                if s:
                    paths.append(s)
    for w in cli_weights or []:
        s = w.strip().strip('"').strip("'")
        if s:
            paths.append(s)
    seen, dedup = set(), []
    for p in paths:
        if p not in seen:
            dedup.append(p); seen.add(p)
    return dedup

def save_pivot_and_heatmap(df_sum: pd.DataFrame, metric: str, out_dir: str, gens: List[str]):
    """
    生成 pivot CSV 与热力图 PNG
    行：train_gen，列：test_gen，值：metric
    """
    os.makedirs(out_dir, exist_ok=True)
    # 确保矩阵按 gens 顺序对齐（缺失填 NaN）
    pivot = df_sum.pivot_table(index="train_gen", columns="test_gen", values=metric, aggfunc="mean")
    # 统一行列集合
    pivot = pivot.reindex(index=gens, columns=gens)
    pivot_csv = os.path.join(out_dir, f"pivot_{metric}.csv")
    pivot.to_csv(pivot_csv, encoding="utf-8-sig")

    # 画热力图
    data = pivot.values.astype(float)
    fig, ax = plt.subplots(figsize=(1.2*len(gens)+2, 1.2*len(gens)+2))
    # 设定颜色范围：忽略全 NaN 的情况
    finite_vals = data[np.isfinite(data)]
    vmin = np.nanmin(finite_vals) if finite_vals.size else 0.0
    vmax = np.nanmax(finite_vals) if finite_vals.size else 1.0
    im = ax.imshow(data, vmin=vmin, vmax=vmax)
    ax.set_title(f"{metric.upper()}  (train_gen × test_gen)")
    ax.set_xticks(range(len(gens))); ax.set_yticks(range(len(gens)))
    ax.set_xticklabels(gens, rotation=45, ha="right")
    ax.set_yticklabels(gens)
    # 数值标注（保留两位小数；NaN 空白）
    for i in range(len(gens)):
        for j in range(len(gens)):
            val = data[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_png = os.path.join(out_dir, f"heatmap_{metric}.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[PIVOT] {metric}: {pivot_csv}")
    print(f"[HEATMAP] {metric}: {out_png}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector_yml", required=True)
    ap.add_argument("--results_root", required=True, help="test_single.py 写 CSV 的根目录（通常是 training/）")
    ap.add_argument("--testpy", required=True, help="training/test_single.py 的路径")
    ap.add_argument("--model_name", required=True, help="仅用于汇总里记录")
    ap.add_argument("--weights_file", default=None, help="包含多个权重绝对路径的文本文件，每行一个")
    ap.add_argument("--weight", action="append", default=None, help="直接传多个 --weight 也行")
    ap.add_argument("--gens", nargs="+", default=DEFAULT_GENERATORS, help="测试生成器列表")
    ap.add_argument("--skip_same", action="store_true", help="跳过 Train[X]→Test[X]")
    ap.add_argument("--summary_csv", required=True)
    ap.add_argument("--omp", type=int, default=None)
    ap.add_argument("--cuda", type=str, default=None)
    ap.add_argument("--heatmap_metrics", nargs="+", default=["auc","t1"],
                    help="需要绘制的指标：auc t1 t0_1 eer acc（默认 auc t1）")
    args = ap.parse_args()

    extra_env = {}
    if args.omp is not None:
        extra_env["OMP_NUM_THREADS"] = str(args.omp)
    if args.cuda is not None:
        extra_env["CUDA_VISIBLE_DEVICES"] = args.cuda

    weight_paths = load_weight_paths(args.weights_file, args.weight)
    if not weight_paths:
        print("[FATAL] 没有提供任何权重路径：请用 --weights_file 或 --weight 指定。")
        sys.exit(2)

    train_pairs: List[Tuple[str, str]] = []
    for wp in weight_paths:
        tg = parse_train_gen_from_weight_path(wp)
        train_pairs.append((tg, wp))
        print(f"[INFO] 权重映射: TrainGen={tg}  ->  {wp}")

    rows = []
    start_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n=== Cross Testing Start @ {start_ts} ===")
    print("Test Generators:", args.gens)

    for train_gen, weight_path in train_pairs:
        if not os.path.exists(weight_path):
            print(f"[WARN] 权重不存在，跳过：{weight_path}")
            continue

        for test_gen in args.gens:
            if args.skip_same and (train_gen.lower() == test_gen.lower()):
                print(f"--- 跳过同源：Train[{train_gen}] → Test[{test_gen}]")
                continue

            print(f"\n--- Train[{train_gen}] → Test[{test_gen}] ---")
            ok = run_one_test(
                testpy=args.testpy,
                detector_yml=args.detector_yml,
                test_gen=test_gen,
                weight_path=weight_path,
                extra_env=extra_env
            )
            if not ok:
                print(f"[ERR] test_single.py 运行失败：Train[{train_gen}] → Test[{test_gen}]，跳过评估。")
                continue

            csv_path = expected_csv_path(args.results_root, train_gen, test_gen)
            if not wait_for_csv(csv_path, timeout_sec=300, poll_interval=2.0):
                print(f"[ERR] 超时未找到结果 CSV：{csv_path}")
                continue

            try:
                m = compute_metrics_from_csv(csv_path)
                print(f"[OK] AUC={m['auc']:.4f}  T1={m['t1']:.4f}  T0.1={m['t0_1']:.4f}  EER={m['eer']:.4f}  ACC={m['acc']}")
            except Exception as e:
                print(f"[ERR] 评估失败（{csv_path}）：{e}")
                continue

            rows.append({
                "model": args.model_name,
                "train_gen": train_gen,
                "test_gen": test_gen,
                "weight_path": weight_path,
                "csv_path": csv_path,
                "auc": m["auc"],
                "t1": m["t1"],
                "t0_1": m["t0_1"],
                "eer": m["eer"],
                "acc": m["acc"],
                "n_samples": m["n"],
            })

    if not rows:
        print("[FATAL] 没有任何可汇总的结果。")
        sys.exit(3)

    df_sum = pd.DataFrame(rows).sort_values(["train_gen", "test_gen"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(args.summary_csv), exist_ok=True)
    df_sum.to_csv(args.summary_csv, index=False, encoding="utf-8-sig")
    print(f"\n=== 汇总完成，已保存：{args.summary_csv} ===")
    print(df_sum.head(12))

    # === 透视表 + 热力图 ===
    out_dir = os.path.dirname(args.summary_csv)
    metrics_ok = {"auc","t1","t0_1","eer","acc"}
    to_plot = [m for m in args.heatmap_metrics if m in metrics_ok]
    if not to_plot:
        to_plot = ["auc","t1"]
    for metric in to_plot:
        save_pivot_and_heatmap(df_sum, metric, out_dir, args.gens)

if __name__ == "__main__":
    main()
