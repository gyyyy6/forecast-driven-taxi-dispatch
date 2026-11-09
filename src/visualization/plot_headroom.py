"""双轴图：空闲运力 vs. 拒单量的时空错峰。

数据来自 ``src.simulation.diagnostics`` 产出的 ``diag_headroom_all.parquet``：

- 左轴：每个 15 分钟片开始时的空闲车数（``n_idle``）
- 右轴：同片内的拒单数（``n_rejected``，即 ``served == 0``）

两张曲线在整个日内几乎互为镜像：闲置高峰（06:00–11:00）恰好是拒单低谷，
拒单高峰（00:00–04:00）恰好是车队几乎全部在途。这张图是"预调度无收益"
的机制证据 —— 不是没有运力，而是运力与缺口从不同时出现。

用法：
    python -m src.visualization.plot_headroom \\
        --headroom data/processed/simulation/diagnostics/diag_headroom_all.parquet \\
        --scenario s002 --policy greedy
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# --------------------------------------------------------------------------- #
# Global style（与 plot_metrics.py 保持一致）
# --------------------------------------------------------------------------- #
sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "SimHei",
            "Microsoft YaHei",
            "Noto Sans SC",
            "Source Han Sans SC",
            "DejaVu Sans",
        ],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.titleweight": "bold",
        "axes.titlesize": 15.5,
        "axes.labelsize": 11,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
    }
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = PROJECT_ROOT / "docs" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

IDLE_COLOR = "#1F4E79"      # 深蓝：供给
REJECT_COLOR = "#C0392B"    # 砖红：缺口
IDLE_BAND = "#DCE9F5"
REJECT_BAND = "#F7DDD9"


def _clean_axes(ax: plt.Axes, *, show_y_grid: bool = True) -> None:
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", which="both", length=0, pad=7, colors="#374151")
    ax.grid(axis="x", visible=False)
    if show_y_grid:
        ax.grid(axis="y", color="#DDE3EA", linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)


def load_hourly(path: Path, scenario: str, policy: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回 (按小时聚合的均值表, 原始 15 分钟明细)。

    小时表只用于画线（跨 seed 先平均，再按小时平均 4 个片）；
    任何**总量**统计都必须回到明细表做 sum，否则会被"先平均再求和"缩水 4 倍。
    """
    df = pd.read_parquet(path)
    df = df[(df["scenario"] == scenario) & (df["policy"] == policy)].copy()
    if df.empty:
        full = pd.read_parquet(path)
        raise SystemExit(
            f"{path} 中没有 scenario={scenario} policy={policy} 的记录；"
            f"可用组合：{sorted(set(zip(full['scenario'], full['policy'])))}"
        )
    if "n_rejected" not in df.columns:
        raise SystemExit(
            "headroom 表缺少 n_rejected 列，请先用新版 diagnostics 重跑：\n"
            "  python -m src.simulation.diagnostics --suite s002,s003 --seeds 8 ..."
        )
    # 24:00 属于次日 00:00，归到 23 点，避免被 reindex 丢掉
    df["hour"] = np.minimum((df["time"] // 60).astype(int), 23)
    hourly = (
        df.groupby("hour")[["n_idle", "n_requests", "n_rejected"]]
        .mean()
        .reindex(range(24))
        .interpolate(limit_direction="both")
    )
    return hourly, df


def _served_rate(headroom_path: Path, scenario: str, policy: str) -> float | None:
    """从同目录的 diag_summary.parquet 读权威服务率（跨 seed 均值）。"""
    summary_path = headroom_path.parent / "diag_summary.parquet"
    if not summary_path.exists():
        return None
    s = pd.read_parquet(summary_path)
    s = s[(s["scenario"] == scenario) & (s["policy"] == policy)]
    if s.empty or "served_rate" not in s.columns:
        return None
    return float(s["served_rate"].mean())


def _band(ax_l: plt.Axes, lo: float, hi: float, color: str) -> None:
    ax_l.axvspan(lo, hi, color=color, alpha=0.55, linewidth=0, zorder=0)


def plot_headroom(
    headroom_path: Path,
    scenario: str = "s002",
    policy: str = "greedy",
    out_name: str = "fig3_headroom_paradox.png",
) -> Path:
    hourly, raw = load_hourly(headroom_path, scenario, policy)
    hours = hourly.index.to_numpy(np.float64)
    idle = hourly["n_idle"].to_numpy(np.float64)
    reject = hourly["n_rejected"].to_numpy(np.float64)

    # 供标注使用的统计量（全部从数据算出，不写死）
    rho = float(np.corrcoef(idle, reject)[0, 1])
    i_idle_peak = int(np.nanargmax(idle))
    i_rej_peak = int(np.nanargmax(reject))
    n_seeds = max(int(raw["seed"].nunique()), 1)
    idle_total_h = raw["idle_veh_min"].sum() / n_seeds / 60.0
    wasted_total_h = raw["wasted_veh_min"].sum() / n_seeds / 60.0
    wasted_share = wasted_total_h / max(idle_total_h, 1e-9)
    # 服务率直接取 summary（权威口径）；headroom 的分片计数会漏掉第一个 15 分钟
    served = _served_rate(headroom_path, scenario, policy)
    if served is None:
        served = 1.0 - raw["n_rejected"].sum() / max(raw["n_requests"].sum(), 1e-9)

    fig, ax = plt.subplots(figsize=(11.6, 6.9))
    fig.subplots_adjust(left=0.075, right=0.925, top=0.775, bottom=0.145)

    # ---- 高亮两段"错峰"窗口 ---------------------------------------------- #
    _band(ax, 6, 11, IDLE_BAND)      # 大量闲置
    _band(ax, 0, 1.35, REJECT_BAND)  # 极度缺车

    # ---- 左轴：空闲车数 -------------------------------------------------- #
    ax.plot(hours, idle, color=IDLE_COLOR, linewidth=2.6, zorder=6,
            marker="o", markersize=4.6, markerfacecolor="white",
            markeredgecolor=IDLE_COLOR, markeredgewidth=1.4)
    ax.fill_between(hours, 0, idle, color=IDLE_COLOR, alpha=0.10, zorder=3)

    # ---- 右轴：拒单数 ---------------------------------------------------- #
    ax2 = ax.twinx()
    ax2.plot(hours, reject, color=REJECT_COLOR, linewidth=2.6, zorder=6,
             marker="s", markersize=4.6, markerfacecolor="white",
             markeredgecolor=REJECT_COLOR, markeredgewidth=1.4)
    ax2.fill_between(hours, 0, reject, color=REJECT_COLOR, alpha=0.08, zorder=2)

    # ---- 坐标轴范围（留出标注空间） -------------------------------------- #
    idle_top = max(idle.max() * 1.30, 10)
    rej_top = max(reject.max() * 1.34, 10)
    ax.set_ylim(0, idle_top)
    ax2.set_ylim(0, rej_top)
    ax.set_xlim(-0.6, 23.6)

    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)])
    ax.set_xlabel("时刻（2023-01-01，s002 场景 ×0.02）", fontsize=11.5, labelpad=9, color="#374151")
    ax.set_ylabel("空闲车数（左轴，辆）", fontsize=11.5, labelpad=9, color=IDLE_COLOR)
    ax2.set_ylabel("拒单数（右轴，单 / 15 分钟）", fontsize=11.5, labelpad=11, color=REJECT_COLOR)
    ax2.tick_params(axis="y", length=0, pad=7, colors="#8E2C21")
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.grid(False)
    _clean_axes(ax)

    # ---- 峰值标注：加粗结论，两个箭头各指一座"山" ------------------------ #
    ax.annotate(
        "06:00-11:00：大量闲置\n拒单为 0",
        xy=(i_idle_peak, idle[i_idle_peak]),
        xytext=(12.6, idle_top * 0.955),
        fontsize=12.5, fontweight="bold", color="#12395C", linespacing=1.5,
        ha="left", va="top", zorder=10,
        arrowprops=dict(arrowstyle="-", color=IDLE_COLOR, linewidth=1.4,
                        connectionstyle="arc3,rad=-0.05", shrinkA=3, shrinkB=5),
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#E7F0F9",
                  edgecolor="#7FA8C9", linewidth=1.2),
    )
    ax2.annotate(
        "00:00-01:00：拒单激增\n仅 1 辆车可调",
        xy=(i_rej_peak, reject[i_rej_peak]),
        xytext=(1.7, rej_top * 0.985),
        fontsize=12.5, fontweight="bold", color="#7C2318", linespacing=1.5,
        ha="left", va="top", zorder=10,
        arrowprops=dict(arrowstyle="-", color=REJECT_COLOR, linewidth=1.4,
                        connectionstyle="arc3,rad=0.0", shrinkA=3, shrinkB=5),
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#FCEDEA",
                  edgecolor="#D99083", linewidth=1.2),
    )

    # ---- 结论徽标：时间互斥（放在两条曲线之间的"空谷"里） ------------------ #
    ax.text(
        0.420, 0.925,
        f"时间互斥（ρ = {rho:+.2f}）",
        transform=ax.transAxes,
        ha="center", va="center",
        fontsize=12.5, fontweight="bold", color="white",
        zorder=11,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#333B4D",
                  edgecolor="#333B4D", linewidth=1.4),
    )

    # ---- 图例 ------------------------------------------------------------ #
    handles = [
        Line2D([0], [0], color=IDLE_COLOR, marker="o", markersize=6,
               markeredgecolor="white", linewidth=2.2, label="空闲车数（左轴）"),
        Line2D([0], [0], color=REJECT_COLOR, marker="s", markersize=6,
               markeredgecolor="white", linewidth=2.2, label="拒单数（右轴）"),
        Patch(facecolor=IDLE_BAND, edgecolor="none", label="闲置高、缺口低"),
        Patch(facecolor=REJECT_BAND, edgecolor="none", label="缺口高、闲置低"),
    ]
    ax.legend(handles=handles, loc="upper left", ncol=4, frameon=False,
              handlelength=1.7, columnspacing=1.5, borderaxespad=0.15,
              bbox_to_anchor=(0.0, 1.10))

    # ---- 标题与结论条 ---------------------------------------------------- #
    fig.suptitle("运力与缺口的时空错峰：预调度为何拿不到收益", y=0.975,
                 fontsize=17, fontweight="bold")
    fig.text(
        0.5, 0.885,
        f"全天闲置 {idle_total_h:,.0f} 车·时，其中仅 {wasted_share * 100:.1f}% 真的接不到单；"
        f"闲置峰值 {idle[i_idle_peak]:.0f} 辆、拒单峰值 {reject[i_rej_peak]:.0f} 单/15min —— "
        f"有车的地方没单，有单的地方没车。",
        ha="center", va="center", fontsize=10.0, color="#2B4C6F",
        bbox=dict(boxstyle="round,pad=0.48", facecolor="#F3F7FB",
                  edgecolor="#C7D7E6", linewidth=0.9),
    )
    fig.text(
        0.925, 0.055,
        f"服务率 {served * 100:.2f}%    |    场景 {scenario} / {policy} 臂",
        ha="right", va="center", fontsize=9.2, color="#6B7280",
    )

    out_path = FIGURE_DIR / out_name
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="绘制空闲运力 vs 拒单的错峰双轴图")
    p.add_argument("--headroom", default=None,
                   help="diag_headroom_all.parquet 路径（默认用 diagnostics 输出目录）")
    p.add_argument("--scenario", default="s002", help="s002 / s003")
    p.add_argument("--policy", default="greedy",
                   help="greedy（不调度基线，推荐）或 forecast")
    p.add_argument("--out", default="fig3_headroom_paradox.png")
    args = p.parse_args()

    path = Path(args.headroom) if args.headroom else (
        PROJECT_ROOT / "data" / "processed" / "simulation" / "diagnostics" / "diag_headroom_all.parquet"
    )
    out = plot_headroom(path, args.scenario, args.policy, args.out)
    print(f"已保存: {out}")


if __name__ == "__main__":
    main()
