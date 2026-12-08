"""Colab 上一条命令跑完 STGCN 六次对照 + CV 四臂，每阶段结束立刻下载。

用法（**在 Colab 单元里用 ``%run``，不要用 ``!python``**）::

    %run notebooks/colab_run_all.py --download

为什么必须 ``%run``
-------------------
``google.colab.files.download()`` 依赖内核与前端的 comm 通道，
用 ``!python`` 起的是子进程、没有这条通道，下载会静默失败。
``%run`` 在当前内核里执行，所以能把 zip 直接推给浏览器。

为什么不用 Drive
----------------
``drive.mount()`` 需要谷歌账号授权，部分环境下拿不到。本脚本因此默认
「每个阶段结束就下载」，不依赖任何云盘；``--drive-dir`` 仍保留为可选。

为什么必须分阶段
----------------
免费版 Colab 空闲约 90 分钟回收虚拟机，磁盘上一切消失。2026-12-08 已经
因此整批丢掉过一次（STGCN 15 min + CV 30 min）。现在每完成一个阶段就
落盘 + 下载 + 打印数字摘要，最坏情况只丢当前阶段。

阶段与跳过规则
--------------
setup  看 ``data/processed/feature_tensor.npy``
stgnn  看 ``colab_results/summary.md``
cv     看 ``data/processed/experiments/cv_spatial/cv_summary.json``
任一存在即跳过，``--force`` 强制重跑。断了重连重跑同一条命令即可续上。
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STGNN_OUT = REPO / "colab_results"
CV_OUT = REPO / "data" / "processed" / "experiments" / "cv_spatial"
ZIP_DIR = Path("/content") if Path("/content").is_dir() else REPO


def sh(cmd: list[str]) -> None:
    print(f"  $ {' '.join(cmd[1:])}", flush=True)
    subprocess.run(cmd, cwd=str(REPO), check=True)


def zip_dir(src: Path, label: str) -> Path | None:
    if not src.exists():
        return None
    base = ZIP_DIR / label
    if base.with_suffix(".zip").exists():
        base.with_suffix(".zip").unlink()
    z = Path(shutil.make_archive(str(base), "zip", src))
    mb = z.stat().st_size / 1e6
    n = sum(1 for p in src.rglob("*") if p.is_file())
    print(f"  打包 {label}.zip：{n} 个文件 / {mb:.2f} MB")
    return z


def download(src: Path, label: str) -> None:
    z = zip_dir(src, label)
    if z is None:
        return
    try:
        from google.colab import files  # 只有内核进程里有 comm 通道
        files.download(str(z))
        print(f"  ↓ 已触发浏览器下载 {z.name}")
    except Exception as exc:  # noqa: BLE001
        print(f"  ! 自动下载不可用（{type(exc).__name__}: {exc}）")
        print(f"    手动执行：from google.colab import files; files.download('{z}')")


def sync(src: Path, drive_dir: Path | None, label: str) -> None:
    if drive_dir is None or not src.exists():
        return
    dst = drive_dir / label
    shutil.copytree(src, dst, dirs_exist_ok=True)
    print(f"  ↑ 已备份 -> {dst}")


def digest() -> dict:
    """把关键数字压成一小段 JSON，直接打印在输出里，作为文件丢失时的兜底。"""
    d: dict = {"generated_at": datetime.now().isoformat(timespec="seconds")}
    csv = STGNN_OUT / "summary.csv"
    if csv.exists():
        d["stgnn_summary_csv"] = csv.read_text(encoding="utf-8").strip().splitlines()
    cvp = CV_OUT / "cv_summary.json"
    if cvp.exists():
        s = json.loads(cvp.read_text(encoding="utf-8"))
        d["cv"] = {
            "baseline": s.get("baseline"),
            "n_folds": len(s.get("folds") or []),
            "arms": {
                k: {
                    "label": v.get("label"),
                    "mae_mean": v.get("mae_mean"),
                    "mae_std": v.get("mae_std"),
                    "wape_mean": v.get("wape_mean"),
                    "delta_mae": (v.get("vs_baseline") or {}).get("delta_mae"),
                    "paired_t": (v.get("vs_baseline") or {}).get("paired_t"),
                }
                for k, v in (s.get("arms") or {}).items()
            },
        }
    return d


def emit_digest(tag: str) -> None:
    d = digest()
    if len(d) <= 1:
        return
    p = ZIP_DIR / "results_digest.json"
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n----- 结果摘要（{tag}，也已写入 {p}）-----")
    print(json.dumps(d, ensure_ascii=False, indent=1))
    print("----- 摘要结束 -----\n", flush=True)


def stage(name: str, marker: Path, args: argparse.Namespace) -> bool:
    if name not in args.stages:
        print(f"[skip] {name}: 未在 --only 中指定")
        return False
    if marker.exists() and not args.force:
        print(f"[skip] {name}: 已有产物 {marker}")
        return False
    return True


def main() -> None:
    p = argparse.ArgumentParser(description="Colab 一键跑完 GPU 侧全部实验")
    p.add_argument("--download", action="store_true",
                   help="每阶段结束触发浏览器下载（需用 %run 执行）")
    p.add_argument("--drive-dir", default=None, help="可选：同时备份到 Drive")
    p.add_argument("--only", default="setup,stgnn,cv")
    p.add_argument("--force", action="store_true")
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

    t_all = time.time()
    print(f"\n{'=' * 70}\n开始 {datetime.now():%Y-%m-%d %H:%M:%S} | 阶段 {sorted(args.stages)}"
          f" | 下载 {'开' if args.download else '关'}\n{'=' * 70}", flush=True)

    # ---------- 1. setup ----------
    if stage("setup", REPO / "data/processed/feature_tensor.npy", args):
        t0 = time.time()
        sh([sys.executable, "notebooks/colab_setup.py"])
        print(f"[ok] setup 用时 {time.time() - t0:.0f}s", flush=True)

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
        print(f"[ok] stgnn 用时 {(time.time() - t0) / 60:.1f} min", flush=True)
        sync(STGNN_OUT, drive_dir, "stgnn_results")
        if args.download:
            download(STGNN_OUT, "stgnn_results")
        emit_digest("stgnn")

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
        print(f"[ok] cv 用时 {(time.time() - t0) / 60:.1f} min", flush=True)
        sync(CV_OUT, drive_dir, "cv_results")
        if args.download:
            download(CV_OUT, "cv_results")
        emit_digest("cv")

    # ---------- 收尾：本次全 skip 时也把已有产物拿出来 ----------
    if args.download and not (args.stages & {"stgnn", "cv"}):
        download(STGNN_OUT, "stgnn_results")
        download(CV_OUT, "cv_results")
    emit_digest("final")

    print(f"\n全部结束，总耗时 {(time.time() - t_all) / 60:.1f} min")
    if (STGNN_OUT / "summary.md").exists():
        print("\n=== STGCN 汇总 ===")
        print((STGNN_OUT / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
