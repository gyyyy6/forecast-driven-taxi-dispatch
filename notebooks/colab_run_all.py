"""Colab 上一条命令跑完 STGCN 六次对照 + CV 四臂，产物增量备份到 Drive。

用法（在 Colab 单元里）::

    from google.colab import drive
    drive.mount('/content/drive')
    !python notebooks/colab_run_all.py --drive-dir /content/drive/MyDrive/hvfhv_results

为什么需要这个脚本
------------------
免费版 Colab 在**空闲约 90 分钟**后回收虚拟机，磁盘上的一切都会消失。
2026-12-08 已经因此整批丢掉过一次结果（STGCN 15 min + CV 30 min 全部白跑）。

所以本脚本把流程切成三个阶段，**每完成一个阶段立刻 copytree 到 Drive**：
最坏情况只丢当前阶段，已完成的不会再跑（下次带同样的参数会自动跳过）。

阶段
----
setup  从 data/release_2023-01/ 还原面板/特征/邻接矩阵，重建 53 MB 特征张量
stgnn  六次对照（r0/r1/r2/r3a/r3b/r4），约 15 分钟
cv     CV 四臂 × 四折，约 30 分钟

跳过规则：``setup`` 看 ``feature_tensor.npy``、``stgnn`` 看 ``colab_results/summary.md``、
``cv`` 看 ``cv_summary.json``；任一存在即视为已完成，加 ``--force`` 可强制重跑。
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STGNN_OUT = REPO / "colab_results"
CV_OUT = REPO / "data" / "processed" / "experiments" / "cv_spatial"


def sh(cmd: list[str]) -> None:
    print(f"  $ {' '.join(cmd[1:])}", flush=True)
    subprocess.run(cmd, cwd=str(REPO), check=True)


def sync(src: Path, drive_dir: Path | None, label: str) -> None:
    """把阶段产物整目录复制到 Drive（覆盖同名文件，不删多余文件）。"""
    if drive_dir is None or not src.exists():
        return
    dst = drive_dir / label
    shutil.copytree(src, dst, dirs_exist_ok=True)
    n = sum(1 for p in src.rglob("*") if p.is_file())
    mb = sum(p.stat().st_size for p in src.rglob("*") if p.is_file()) / 1e6
    print(f"  ↑ 已备份 {n} 个文件 / {mb:.1f} MB -> {dst}", flush=True)


def stage(name: str, marker: Path, args: argparse.Namespace) -> bool:
    """返回 True 表示本阶段需要执行。"""
    if name not in args.stages:
        print(f"[skip] {name}: 未在 --only 中指定")
        return False
    if marker.exists() and not args.force:
        print(f"[skip] {name}: 已有产物 {marker}")
        return False
    return True


def main() -> None:
    p = argparse.ArgumentParser(description="Colab 一键跑完 GPU 侧全部实验")
    p.add_argument("--drive-dir", default=None,
                   help="Drive 备份目录，如 /content/drive/MyDrive/hvfhv_results")
    p.add_argument("--only", default="setup,stgnn,cv",
                   help="要跑的阶段，逗号分隔：setup,stgnn,cv")
    p.add_argument("--force", action="store_true", help="忽略已有产物，强制重跑")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--arms", default="e0,spatial,spatial_add,spatial_tw")
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--test-days", type=float, default=3.5)
    args = p.parse_args()

    args.stages = {s.strip() for s in args.only.split(",") if s.strip()}
    drive_dir = Path(args.drive_dir).expanduser() if args.drive_dir else None
    if drive_dir is not None:
        drive_dir.mkdir(parents=True, exist_ok=True)
        print(f"Drive 备份目录: {drive_dir}")

    t_all = time.time()
    print(f"\n{'=' * 70}\n开始 {datetime.now():%Y-%m-%d %H:%M:%S} | 阶段 {sorted(args.stages)}\n{'=' * 70}")

    # ---------- 1. setup ----------
    if stage("setup", REPO / "data/processed/feature_tensor.npy", args):
        t0 = time.time()
        sh([sys.executable, "notebooks/colab_setup.py"])
        print(f"[ok] setup 用时 {time.time() - t0:.0f}s")

    # ---------- 2. STGCN 六次对照 ----------
    if stage("stgnn", STGNN_OUT / "summary.md", args):
        t0 = time.time()
        sh([
            sys.executable, "notebooks/colab_stgnn_runner.py", "--full",
            "--epochs", str(args.epochs),
            "--patience", str(args.patience),
            "--batch-size", str(args.batch_size),
            "--no-zip",          # 由本脚本统一打包，避免 zip 自包含
        ])
        print(f"[ok] stgnn 用时 {(time.time() - t0) / 60:.1f} min")
        sync(STGNN_OUT, drive_dir, "stgnn_results")

    # ---------- 3. CV 四臂 ----------
    if stage("cv", CV_OUT / "cv_summary.json", args):
        t0 = time.time()
        sh([
            sys.executable, "-m", "src.models.cv_eval",
            "--features", "data/processed/features_spatial.parquet",
            "--arms", args.arms,
            "--folds", str(args.folds),
            "--test-days", str(args.test_days),
            "--out-dir", str(CV_OUT),
        ])
        print(f"[ok] cv 用时 {(time.time() - t0) / 60:.1f} min")
        sync(CV_OUT, drive_dir, "cv_results")

    # ---------- 收尾：兜底再同步一次（覆盖"本次全 skip"的情况） ----------
    sync(STGNN_OUT, drive_dir, "stgnn_results")
    sync(CV_OUT, drive_dir, "cv_results")

    if drive_dir is not None:
        info = drive_dir / "RUN_INFO.txt"
        with info.open("a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} | 总耗时 "
                    f"{(time.time() - t_all) / 60:.1f} min | stages={sorted(args.stages)}\n")
        print(f"\n备份目录内容: {sorted(p.name for p in drive_dir.iterdir())}")

    print(f"\n全部结束，总耗时 {(time.time() - t_all) / 60:.1f} min")
    if (STGNN_OUT / "summary.md").exists():
        print("\n=== STGCN 汇总 ===")
        print((STGNN_OUT / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
