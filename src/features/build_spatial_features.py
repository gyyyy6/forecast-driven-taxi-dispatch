"""构建 slot96 时段编码与空间（全市/邻域）滞后特征。

动机（外部评审 §4.2 / §1.1）
---------------------------
1. 时段编码：``hour`` 只有 24 档，15 分钟粒度下同一小时内 4 个时间片无法区分。
   ``slot = hour*4 + minute//15``（0~95）配合正余弦编码，周期 96，粒度对齐采样频率。
2. 空间信息：LightGBM 只有 15 个局部滞后列，构造不出"今天整体是旺是淡"这个全局轴。
   补两类特征即可，不需要图网络：
   - ``city_lag_1``：全市需求总量（t−1），全局活动强度；
   - ``nbr_lag_{1,4,96}``：k=8 邻域均值（t−k），局部空间信号。

邻域为什么用**质心 kNN** 而不是 OD/hybrid 图
-------------------------------------------
实测：``adjacency.npy``（hybrid，α=0.5）密度 **0.82**，平均每行 216 个非零邻居
——因为 OD 计数做了 ``log1p``，任何有 1 单往来的区域对都会变成 ≥0.69 的权重。
在这种图上做"邻居均值"等于做"全市均值"，与 ``city_lag_1`` 完全共线，白加一列。
所以邻域一律用质心 k=8 的物理邻居（严格 8 个），保证是**局部**信号。

防泄漏
------
所有新特征只用 **t−1 及以前** 的需求值，不含任何同期或未来信息；
邻域聚合用行归一化邻接矩阵并把对角线清零（真邻居，不含自身）。
暖机期为 NaN，交给 LightGBM 的缺失分支处理，与 ``lag_672`` 的既有处理一致。

输出
----
``data/processed/features_spatial.parquet`` —— 原特征表 + 6 个新列（不覆盖原表）。

用法::

    python -m src.features.build_spatial_features
    python -m src.features.build_spatial_features --k 8 --base data/processed/features.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, make_logger, resolve
from src.features.graph import build_centroid_adjacency

log = make_logger("build_spatial_features")

NEW_COLS = [
    "slot_sin", "slot_cos",
    "city_lag_1",
    "nbr_lag_1", "nbr_lag_4", "nbr_lag_96",
]


def load_wide(panel_path: Path) -> tuple[np.ndarray, pd.DatetimeIndex, np.ndarray]:
    """把长表转成 [T, N] 宽表，返回 (values, timestamps, zones)。"""
    df = pd.read_parquet(panel_path, columns=["timestamp", "zone_id", "demand"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    ts = pd.DatetimeIndex(np.sort(df["timestamp"].unique()))
    zones = np.sort(df["zone_id"].unique())
    wide = (
        df.pivot(index="timestamp", columns="zone_id", values="demand")
        .reindex(index=ts, columns=zones)
        .fillna(0.0)
    )
    return wide.to_numpy(np.float32), ts, zones.astype(np.int64)


def neighbor_matrix(centroids: Path, zones: np.ndarray, k: int) -> np.ndarray:
    """质心 kNN 图 → 行归一化、对角线清零 → 纯邻居聚合（严格 k 个邻居）。"""
    adj, info = build_centroid_adjacency(
        centroids, zones, k=k, normalize="row", add_self_loops=False
    )
    a = np.asarray(adj, dtype=np.float64).copy()
    np.fill_diagonal(a, 0.0)
    deg = a.sum(axis=1, keepdims=True)
    deg[deg == 0] = 1.0
    w = (a / deg).astype(np.float32)
    log.info("邻域图：质心 k=%d，平均邻居数 %.2f，密度 %.4f",
             k, float((w > 0).sum(axis=1).mean()), float((w > 0).mean()))
    return w


def shifted(x: np.ndarray, lag: int) -> np.ndarray:
    """沿时间轴下移 lag 步，前 lag 行填 NaN（严格只用 t-lag 及以前）。"""
    out = np.full(x.shape, np.nan, dtype=np.float32)
    if lag < x.shape[0]:
        out[lag:] = x[:-lag]
    return out


def build(base: Path, panel: Path, centroids: Path, k: int, out_path: Path) -> pd.DataFrame:
    values, ts, zones = load_wide(panel)
    n_t, n_z = values.shape
    log.info("面板 %s: %d 时间片 × %d 区域", panel.name, n_t, n_z)

    w = neighbor_matrix(centroids, zones, k)

    feats: dict[str, np.ndarray] = {}

    # ---- slot96 编码 ----
    slot = (ts.hour * 4 + ts.minute // 15).to_numpy().astype(np.float32)
    ang = 2.0 * np.pi * slot / 96.0
    feats["slot_sin"] = np.sin(ang).astype(np.float32)
    feats["slot_cos"] = np.cos(ang).astype(np.float32)

    # ---- 全市活动强度 ----
    city = values.sum(axis=1, keepdims=True)
    feats["city_lag_1"] = np.repeat(shifted(city, 1), n_z, axis=1)

    # ---- 邻域均值 ----
    for lag in (1, 4, 96):
        s = shifted(values, lag)                       # [T, N]
        warm = np.isnan(s).all(axis=1)                 # 整行都缺 → 暖机期
        nbr = np.nan_to_num(s, nan=0.0) @ w.T          # 邻居加权均值
        nbr[warm] = np.nan
        feats[f"nbr_lag_{lag}"] = nbr.astype(np.float32)

    # ---- 拼回长表（以 features.parquet 为底，保留 18 列原特征）----
    df = pd.read_parquet(base)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    log.info("底表 %s: %d 行 × %d 列", base.name, len(df), df.shape[1])

    pos = pd.Index(ts).get_indexer(df["timestamp"])
    if (pos < 0).any():
        raise ValueError("底表存在面板之外的时间戳，请确认两者同源")
    # 行序约定：底表按 (timestamp, zone_id) 排序，zone 顺序与 zones 一致
    zone_pos = np.searchsorted(zones, df["zone_id"].to_numpy())
    if (zone_pos >= n_z).any():
        raise ValueError("底表存在面板之外的 zone_id")

    for col in NEW_COLS:
        a = feats[col]
        df[col] = a[pos] if a.ndim == 1 else a[pos, zone_pos]
        n_nan = int(df[col].isna().sum())
        log.info("  + %-12s 缺失 %6d 行（%.2f%%）", col, n_nan, 100 * n_nan / len(df))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, compression="zstd", index=False)
    log.info("已写出 %s（%.1f MB，%d 行 × %d 列）",
             out_path, out_path.stat().st_size / 1e6, len(df), df.shape[1])
    return df


def report(df: pd.DataFrame) -> None:
    """打印新特征与既有特征的冗余度，用于判断"是不是白加"。"""
    pairs = [
        ("nbr_lag_1", "lag_1"), ("nbr_lag_4", "lag_4"),
        ("nbr_lag_96", "lag_96"), ("city_lag_1", "lag_1"),
        ("city_lag_1", "nbr_lag_1"), ("slot_sin", "hour_sin"),
    ]
    print("\n=== 新特征与既有特征的 Pearson 相关（|r|>0.95 视为冗余）===")
    for new, old in pairs:
        if new in df.columns and old in df.columns:
            sub = df[[new, old]].dropna()
            if len(sub) > 10:
                r = float(np.corrcoef(sub[new], sub[old])[0, 1])
                flag = "  ← 冗余" if abs(r) > 0.95 else ""
                print(f"  {new:12s} vs {old:10s}  r = {r:+.3f}   n={len(sub):,}{flag}")


def main() -> None:
    p = argparse.ArgumentParser(description="构建 slot96 + 空间滞后特征")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--base", default=None, help="底表，默认 paths.features")
    p.add_argument("--panel", default=None)
    p.add_argument("--centroids", default=None)
    p.add_argument("--k", type=int, default=8, help="质心 kNN 邻居数")
    p.add_argument("--out", default=None)
    p.add_argument("--no-report", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config)
    base = resolve(args.base or cfg["paths"]["features"])
    panel = resolve(args.panel or cfg["paths"]["panel"])
    centroids = resolve(args.centroids or cfg["paths"]["zone_centroids"])
    out = resolve(args.out or "data/processed/features_spatial.parquet")

    df = build(base, panel, centroids, args.k, out)
    if not args.no_report:
        report(df)


if __name__ == "__main__":
    main()
