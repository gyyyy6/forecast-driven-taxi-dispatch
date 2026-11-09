"""空间互斥证据图：1,678 个覆盖空洞，最近闲车也要 56 分钟。

左轴：每个 5 分钟区间的空洞区次数；右轴：累计占比。
横轴从 0 起画，`0–30` 分钟区间**全空** —— 这就是"派单半径内没有车"的定义；
所有柱体都落在 30 分钟之后，中位数 56.2 分钟，约为 15 分钟决策预算的 4 倍。

用法：
    python -m src.visualization.plot_hole_eta            # s002, 00:00–12:00
    python -m src.visualization.plot_hole_eta --scenario s003
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import load_config, resolve
from src.simulation.diagnostics import coverage_holes, travel_matrix
from src.simulation.env import DispatchSimulation, load_demand, load_geo, generate_requests
from src.simulation.policy import make_policy

sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["SimHei", "Microsoft YaHei", "Noto Sans SC",
                            "Source Han Sans SC", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
    }
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = PROJECT_ROOT / "docs" / "figures"
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "simulation"
BAR_COLOR = "#5B7C99"
MEDIAN_COLOR = "#1F4E79"
BUDGET_COLOR = "#C0392B"
EMPTY_BAND = "#FBE9E7"


def collect(cfg_all: dict, scenario: str, start: pd.Timestamp, end: pd.Timestamp,
            seed: int = 42) -> tuple[pd.DataFrame, float]:
    """跑一遍 greedy（不调度）基线，取快照并算覆盖空洞。"""
    cfg = dict(cfg_all["simulation"])
    horizon = (end - start).total_seconds() / 60.0
    geo = load_geo(cfg_all["paths"]["zone_centroids"], 1, 263)
    demand = load_demand(resolve(f"data/processed/simulation/fixture_pred_day_{scenario}.parquet"),
                         start, end, 1, 263)

    rng = np.random.default_rng(seed)
    requests = generate_requests(demand, rng)
    first = demand.iloc[:4].sum(axis=0).to_numpy(np.float64)
    initial = rng.choice(geo.zones, size=int(cfg.get("n_vehicles", 200)),
                         p=first / first.sum())

    sim = DispatchSimulation(requests, initial, geo, make_policy("greedy", **cfg),
                             cfg, start, horizon)
    sim.enable_diagnostics()
    sim.run(demand.index, demand)

    T = travel_matrix(geo.dist_km, float(cfg.get("speed_kmh", 25)))
    holes = coverage_holes(sim.diag_snapshots, demand, T, int(geo.zones[0]),
                           float(cfg.get("max_wait_min", 30.0)),
                           float(cfg.get("reposition_every_min", 15.0)))
    return holes, float(cfg.get("max_wait_min", 30.0))


def plot(holes: pd.DataFrame, max_wait: float, decision_min: float,
         scenario: str, out_name: str, budget_min: float = 15.0) -> Path:
    eta = holes.loc[np.isfinite(holes["eta_nearest"]), "eta_nearest"].to_numpy(np.float64)
    n_inf = int((~np.isfinite(holes["eta_nearest"])).sum())
    n_total = len(holes)
    med = float(np.median(eta)) if eta.size else float("nan")
    p75 = float(np.percentile(eta, 75)) if eta.size else float("nan")
    reachable = int((eta <= budget_min).sum())

    bins = np.arange(30, 126, 5)
    fig, ax = plt.subplots(figsize=(11.2, 6.4))
    fig.subplots_adjust(left=0.085, right=0.905, top=0.79, bottom=0.145)

    # 0–30 分钟：派单半径内，按定义不可能出现空洞 —— 画出来就是为了"空"
    ax.axvspan(0, max_wait, color=EMPTY_BAND, zorder=0)
    ax.hist(eta, bins=bins, color=BAR_COLOR, edgecolor="white", linewidth=1.2, zorder=3)

    ax.axvline(budget_min, color=BUDGET_COLOR, linewidth=1.6, linestyle=(0, (5, 3)), zorder=5)
    ax.axvline(med, color=MEDIAN_COLOR, linewidth=1.8, linestyle=(0, (1.2, 2.2)), zorder=5)

    ax.set_xlim(0, 125)
    ax.set_xlabel("空洞区到最近空闲车的行程时间（分钟）", fontsize=11.5, labelpad=9, color="#374151")
    ax.set_ylabel("空洞区次（每 5 分钟，个）", fontsize=11.5, labelpad=9, color="#374151")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=7, colors="#374151")
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color="#DDE3EA", linewidth=0.8)
    ax.set_axisbelow(True)

    # 右轴：累计占比
    ax2 = ax.twinx()
    order = np.sort(eta)
    ax2.plot(order, np.arange(1, order.size + 1) / order.size * 100.0,
             color="#8A6A3B", linewidth=2.0, zorder=6)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("累计占比（%）", fontsize=11, labelpad=11, color="#8A6A3B")
    ax2.tick_params(length=0, pad=7, colors="#8A6A3B")
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.grid(False)

    # 标注：空区间（放在 0–15 之间，不压到红色虚线）
    ax.text(
        max_wait * 0.27, ax.get_ylim()[1] * 0.80,
        "半径内\n0 个",
        ha="center", va="center", fontsize=11.0, fontweight="bold",
        color="#9C3B2E", linespacing=1.5,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white",
                  edgecolor="#D9A79C", linewidth=1.0),
        zorder=9,
    )
    # 标注：决策预算线（水平放在底部空白处）
    ax.text(
        budget_min + 1.2, ax.get_ylim()[1] * 0.10,
        f"{budget_min:.0f} 分钟决策预算",
        ha="left", va="bottom", fontsize=10.0, color=BUDGET_COLOR, zorder=9,
    )
    # 标注：中位数
    ax.text(
        med + 2.2, ax.get_ylim()[1] * 0.93,
        f"中位数 {med:.1f} 分钟\np75 {p75:.1f} 分钟",
        ha="left", va="top", fontsize=10.8, fontweight="bold",
        color=MEDIAN_COLOR, linespacing=1.5, zorder=9,
    )

    fig.suptitle("空间互斥：能补的洞太远，够得着的地方没有洞", y=0.975,
                 fontsize=17, fontweight="bold")
    fig.text(
        0.5, 0.895,
        f"{scenario} 前 12 小时共 {n_total:,} 个覆盖空洞区次；"
        f"最近空闲车的行程时间中位数 {med:.1f} 分钟，"
        f"是 {budget_min:.0f} 分钟决策预算的 {med / budget_min:.1f} 倍 —— "
        f"没有一次来得及。",
        ha="center", va="center", fontsize=10.3, color="#2B4C6F",
        bbox=dict(boxstyle="round,pad=0.48", facecolor="#F3F7FB",
                  edgecolor="#C7D7E6", linewidth=0.9),
    )
    fig.text(
        0.905, 0.055,
        f"入图 {eta.size:,} 次；另有 {n_inf:,} 次发生在全城无空闲车的时刻    |    greedy 基线（不调度）",
        ha="right", va="center", fontsize=9.2, color="#6B7280",
    )

    out = FIGURE_DIR / out_name
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"空洞区次 {n_total} | 有限 ETA {eta.size} | 中位数 {med:.1f} | "
          f"p75 {p75:.1f} | ≤{budget_min:.0f}min {reachable} 次 | 无车可调 {n_inf} 次")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="覆盖空洞的最近闲车 ETA 分布")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--scenario", default="s002")
    p.add_argument("--start", default="2023-01-01 00:00")
    p.add_argument("--end", default="2023-01-01 12:00")
    p.add_argument("--budget", type=float, default=15.0, help="一次决策的行程预算（分钟）")
    p.add_argument("--out", default="fig4_hole_eta.png")
    args = p.parse_args()

    cfg_all = load_config(args.config)
    holes, max_wait = collect(cfg_all, args.scenario,
                              pd.Timestamp(args.start), pd.Timestamp(args.end))
    if holes.empty:
        raise SystemExit("没有找到覆盖空洞，检查场景或时间窗")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pq = DATA_DIR / f"hole_eta_{args.scenario}.parquet"
    holes.to_parquet(pq, index=False)
    out = plot(holes, max_wait, float(args.budget), args.scenario, args.out)
    print(f"明细 -> {pq}\n图 -> {out}")


if __name__ == "__main__":
    main()
