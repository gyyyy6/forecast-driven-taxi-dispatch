"""Colab / GPU 机器上一键跑完 STGCN 复现性对照实验。

本地（Windows + 无 torch）无法验证 torch 代码，因此把训练放到 Colab 上跑，
本脚本负责把 5 个配置串起来、收集指标、打印对比表。

用法::

    # 0) 冒烟（2 分钟）：确认数据/依赖/代码都对，不产生正式结果
    python notebooks/colab_stgnn_runner.py --smoke

    # 1) 正式（约 40~70 分钟，T4）
    python notebooks/colab_stgnn_runner.py --full

    # 2) 只跑某几个
    python notebooks/colab_stgnn_runner.py --runs r1_bugfix,r4_struct

产物::

    colab_results/
      <tag>_metrics.json     # 该次运行的完整指标
      <tag>_run.json         # 环境/超参/图来源
      <tag>_adjacency.npy    # 实际使用的图（审计用）
      summary.csv / summary.md

对照矩阵（对应 docs/review_response.md §2.1 / §2.4 / §4.3）::

    r0_legacy   二次归一化图 + 旧结构   → 复现历史 4.4314，确认 bug 的现场
    r1_bugfix   正确图（全月）  + 旧结构   → 单独量化"二次归一化"的影响
    r2_clean    训练期图        + 旧结构   → 单独量化"OD 泄漏"的影响（预期 ≈0）
    r3_det_a/b  训练期图        + 旧结构   → 同种子跑两次，验证逐位可复现
    r4_struct   训练期图        + 因果卷积/拼接读出/节点嵌入 → 结构修正的收益
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROC = REPO / "data" / "processed"
OUT = REPO / "colab_results"

# tag -> (邻接矩阵, 额外 CLI 参数, 说明)
RUNS: dict[str, tuple[str, list[str], str]] = {
    "r0_legacy": (
        "adjacency_doublenorm.npy",
        [],
        "二次归一化图 + 旧结构（复现历史结果）",
    ),
    "r1_bugfix": (
        "adjacency.npy",
        [],
        "正确图（全月）+ 旧结构",
    ),
    "r2_clean": (
        "adjacency_trainonly.npy",
        [],
        "训练期图（无泄漏）+ 旧结构",
    ),
    "r3_det_a": (
        "adjacency_trainonly.npy",
        [],
        "可复现性 A（同种子第 1 次）",
    ),
    "r3_det_b": (
        "adjacency_trainonly.npy",
        [],
        "可复现性 B（同种子第 2 次）",
    ),
    "r4_struct": (
        "adjacency_trainonly.npy",
        ["--causal", "--head-mode", "concat", "--node-emb", "8"],
        "训练期图 + 因果卷积 + 拼接读出 + 节点嵌入",
    ),
}


def run_one(tag: str, epochs: int, patience: int, seed: int, batch_size: int,
            extra_env: dict | None = None) -> dict:
    adj_file, extra, desc = RUNS[tag]
    adj_path = PROC / adj_file
    if not adj_path.exists():
        raise FileNotFoundError(f"[{tag}] 缺少邻接矩阵 {adj_path}")

    cmd = [
        sys.executable, "-m", "src.models.train_stgnn",
        "--config", "configs/default.yaml",
        "--adjacency", str(adj_path),
        "--tag", tag,
        "--seed", str(seed),
        "--epochs", str(epochs),
        "--patience", str(patience),
        "--batch-size", str(batch_size),
        "--artifact-dir", str(OUT),
        "--no-canonical",     # 不覆盖 pred_test.parquet / stgnn_latest.*
        "--no-plot",
        *extra,
    ]
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)

    print(f"\n{'=' * 78}\n[{tag}] {desc}\n{'=' * 78}", flush=True)
    print(" ".join(cmd), flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(REPO), env=env)
    dt = time.time() - t0
    if proc.returncode != 0:
        print(f"[{tag}] 失败，返回码 {proc.returncode}", file=sys.stderr)
        return {"tag": tag, "desc": desc, "ok": False, "seconds": dt}

    mpath = OUT / f"{tag}_metrics.json"
    if not mpath.exists():
        return {"tag": tag, "desc": desc, "ok": False, "seconds": dt,
                "error": "metrics.json 未生成"}
    m = json.loads(mpath.read_text(encoding="utf-8"))
    met = m.get("metrics") or {}
    return {
        "tag": tag,
        "desc": desc,
        "ok": True,
        "seconds": dt,
        "mae": met.get("mae"),
        "rmse": met.get("rmse"),
        "wape_pct": met.get("wape_pct", (met.get("wape") or 0) * 100),
        "best_epoch": m.get("best_epoch"),
        "epochs_run": m.get("epochs_run"),
        "n_parameters": m.get("n_parameters"),
        "adjacency": m.get("adjacency"),
        "self_loop": (m.get("adjacency_diag") or {}).get("self_loop_mean"),
    }


def write_summary(rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ok = [r for r in rows if r.get("ok")]
    # ---- CSV ----
    cols = ["tag", "desc", "ok", "mae", "rmse", "wape_pct", "best_epoch",
            "epochs_run", "n_parameters", "self_loop", "seconds"]
    lines = [",".join(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, float):
                v = f"{v:.4f}"
            cells.append("" if v is None else str(v).replace(",", ";"))
        lines.append(",".join(cells))
    (OUT / "summary.csv").write_text("\n".join(lines), encoding="utf-8")

    # ---- Markdown 对比表 ----
    md = ["| 运行 | 说明 | MAE | RMSE | WAPE% | 最佳 epoch | 自环权重 | 耗时 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        if r.get("ok"):
            md.append(
                f"| `{r['tag']}` | {r['desc']} | {r['mae']:.4f} | {r['rmse']:.4f} | "
                f"{r['wape_pct']:.2f} | {r['best_epoch']} | {r['self_loop']:.4f} | "
                f"{r['seconds'] / 60:.1f} min |"
            )
        else:
            md.append(f"| `{r['tag']}` | {r['desc']} | — | — | — | — | — | 失败 |")

    # ---- 关键差值 ----
    by = {r["tag"]: r for r in ok}
    md.append("")
    md.append("### 关键差值")
    md.append("")

    def delta(a: str, b: str, label: str) -> None:
        if a in by and b in by:
            d = by[a]["mae"] - by[b]["mae"]
            dw = by[a]["wape_pct"] - by[b]["wape_pct"]
            md.append(f"- **{label}**：ΔMAE = {d:+.4f}，ΔWAPE = {dw:+.2f}pp")
        else:
            md.append(f"- **{label}**：缺少 {a} 或 {b}")

    delta("r1_bugfix", "r0_legacy", "修二次归一化（r1 − r0，负数=修好了）")
    delta("r2_clean", "r1_bugfix", "消除 OD 泄漏（r2 − r1，预期 ≈0）")
    delta("r4_struct", "r2_clean", "结构修正（r4 − r2）")
    if "r3_det_a" in by and "r3_det_b" in by:
        a, b = by["r3_det_a"], by["r3_det_b"]
        same = abs(a["mae"] - b["mae"]) < 1e-9
        md.append(
            f"- **可复现性**：两次 MAE {a['mae']:.6f} vs {b['mae']:.6f}，"
            f"{'逐位一致 ✅' if same else '不一致 ❌（检查 CUBLAS_WORKSPACE_CONFIG / 早停）'}"
        )

    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n" + "\n".join(md), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true", help="2 分钟冒烟：2 epoch，只跑 r1")
    p.add_argument("--full", action="store_true", help="正式跑全部 5 个配置")
    p.add_argument("--runs", default=None, help="逗号分隔的 tag，如 r1_bugfix,r4_struct")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--smoke-epochs", type=int, default=2)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--no-zip", action="store_true", help="不打包（由调用方负责）")
    args = p.parse_args()

    global OUT
    if args.out_dir:
        OUT = Path(args.out_dir).resolve()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        tags, epochs, patience = ["r1_bugfix"], args.smoke_epochs, 0
        print(">>> 冒烟模式：只跑 1 个配置 2 epoch，用于验证环境")
    elif args.runs:
        tags = [t.strip() for t in args.runs.split(",") if t.strip()]
        epochs, patience = args.epochs, args.patience
    elif args.full:
        tags, epochs, patience = list(RUNS), args.epochs, args.patience
    else:
        p.error("需要 --smoke / --full / --runs 之一")

    unknown = [t for t in tags if t not in RUNS]
    if unknown:
        p.error(f"未知 tag: {unknown}，可选: {list(RUNS)}")

    import torch  # noqa: F401  仅用于打印环境
    print(f"torch {torch.__version__}, cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    rows = [run_one(t, epochs, patience, args.seed, args.batch_size) for t in tags]
    write_summary(rows)

    # 打包，方便从 Colab 下载。
    # 注意：zip 必须写到 OUT 之外。shutil.make_archive 用 os.walk 边遍历边写，
    # 如果目标 zip 落在被压缩的目录里，它会把自己也收进去并持续增长——
    # 2026-12-08 在 Colab 上"卡在打包 4 分钟"就是这个原因。
    if not args.smoke and not args.no_zip:
        zip_base = str(OUT.parent / "stgnn_results")
        shutil.make_archive(zip_base, "zip", OUT)
        print(f"\n打包完成: {zip_base}.zip")


if __name__ == "__main__":
    main()
