"""在 Colab（或任何新机器）上一条命令准备好全部数据，无需上传任何文件。

设计前提
--------
仓库里已经跟踪了 ``data/release_2023-01/`` 这个"小数据发布包"：
面板、特征长表、质心表，以及三个 277 KB 的邻接矩阵。
唯一没有入库的是 53 MB 的 ``feature_tensor.npy``——但它是**从面板确定性
推导**出来的（``src/features/build_features.py``），在 Colab 上重建约 30 秒。

所以 ``git clone`` 之后跑本脚本，就能得到训练所需的一切。

用法::

    python notebooks/colab_setup.py            # 常规
    python notebooks/colab_setup.py --force    # 强制重建所有派生文件

产出
----
``data/processed/`` 下：demand_panel / features / sample_* / 邻接矩阵 /
feature_tensor.npy / features_spatial.parquet，以及训练要写的四个空目录。
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SURFACE = REPO / "src" / "features"
RELEASE = REPO / "data" / "release_2023-01"
PROC = REPO / "data" / "processed"
RAW = REPO / "data" / "raw"

# 直接从发布包平移到 data/processed
COPY_TO_PROC = [
    "demand_panel.parquet",
    "demand_panel.meta.json",
    "features.parquet",
    "feature_list.json",
    "sample_day.parquet",
    "sample_month.parquet",
]
# 发布包 graph/ 子目录里的邻接矩阵
COPY_GRAPH = [
    "adjacency.npy",
    "adjacency.meta.json",
    "adjacency_trainonly.npy",
    "adjacency_trainonly.meta.json",
    "adjacency_doublenorm.npy",
]
# 质心/区域表要放到 data/raw（config 里 paths.zone_centroids 指这里）
COPY_TO_RAW = ["taxi_zone_centroids.csv", "taxi_zone_lookup.csv"]

# 训练时会被写入的目录，提前建好避免 FileNotFoundError
WORK_DIRS = ["models", "predictions", "logs", "simulation", "experiments"]


def ok(msg: str) -> None:
    print(f"  \u2713 {msg}")


def run(module: str, *args: str) -> None:
    cmd = [sys.executable, "-m", module, *args]
    print(f"  $ {' '.join(cmd[1:])}")
    r = subprocess.run(cmd, cwd=str(REPO))
    if r.returncode != 0:
        raise SystemExit(f"失败：python -m {module} 返回 {r.returncode}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="重建 feature_tensor / 空间特征")
    args = ap.parse_args()

    if not RELEASE.exists():
        raise SystemExit(
            f"找不到发布包 {RELEASE}。\n"
            "请确认在仓库根目录运行，且已 git clone 完整（data/release_2023-01/ 必须存在）。"
        )

    print("[1/5] 目录准备")
    for d in [PROC, RAW, *[PROC / w for w in WORK_DIRS]]:
        d.mkdir(parents=True, exist_ok=True)
    ok(f"{PROC} 与 {len(WORK_DIRS)} 个工作子目录")

    print("[2/5] 发布包 → data/processed")
    for name in COPY_TO_PROC:
        shutil.copy2(RELEASE / name, PROC / name)
    ok(f"{len(COPY_TO_PROC)} 个面板/特征文件")

    print("[3/5] 邻接矩阵 → data/processed")
    for name in COPY_GRAPH:
        src = RELEASE / "graph" / name
        if not src.exists():
            raise SystemExit(f"发布包缺 {src}")
        shutil.copy2(src, PROC / name)
    ok(f"{len(COPY_GRAPH)} 个图文件（含无泄漏图与 bug 现场图）")

    print("[4/5] 质心表 → data/raw")
    for name in COPY_TO_RAW:
        shutil.copy2(RELEASE / name, RAW / name)
    ok(", ".join(COPY_TO_RAW))

    print("[5/5] 重建派生张量")
    tensor = PROC / "feature_tensor.npy"
    if args.force or not tensor.exists():
        run("src.features.build_features")
        ok(f"feature_tensor.npy {tensor.stat().st_size / 1e6:.1f} MB")
    else:
        ok(f"feature_tensor.npy 已存在（{tensor.stat().st_size / 1e6:.1f} MB），跳过")

    spatial = PROC / "features_spatial.parquet"
    if args.force or not spatial.exists():
        run("src.features.build_spatial_features")
        ok(f"features_spatial.parquet {spatial.stat().st_size / 1e6:.1f} MB")
    else:
        ok("features_spatial.parquet 已存在，跳过")

    # ---- 自检 ----
    print("\n自检")
    need = ["demand_panel.parquet", "features.parquet", "feature_tensor.npy",
            "features_spatial.parquet", "adjacency.npy",
            "adjacency_trainonly.npy", "adjacency_doublenorm.npy"]
    missing = [n for n in need if not (PROC / n).exists()]
    for n in need:
        p = PROC / n
        flag = "✓" if p.exists() else "✗"
        size = f"{p.stat().st_size / 1e6:6.1f} MB" if p.exists() else "  缺失"
        print(f"  {flag} {n:32s} {size}")
    if missing:
        raise SystemExit(f"缺少 {missing}")
    print("\n准备完成，可以跑 notebooks/colab_stgnn_full.ipynb 的第 5/6 单元。")


if __name__ == "__main__":
    main()
