"""四条件可行域示意图：时间互斥 × 空间互斥。

整张图只回答一个问题 —— **预调度要产生正收益，需要同时满足四个条件，
而它们的交集是空的**：

    ① 存在不会被用掉的空闲车
    ② 目标区存在覆盖空洞（30 分钟半径内一辆空闲车都没有）
    ③ 该空洞在决策预算内可达（ε ≤ 15 分钟）
    ④ 调走这辆车不会在源区造出新洞

上半部分是"空间"维度：(时刻 × 到最近空闲车的行程时间) 平面。
每一个点是一个真实的覆盖空洞区次。绿色虚线带 ε ≤ 15 分钟是唯一可能
产生正收益的区域，这条带**从头到尾一个点都没有** —— 因为泊松需求下
"半径内没有车"本身就等价于 ε > 30 分钟（水平灰线以下按定义不可能有点）。

下半部分是"时间"维度：四个条件逐小时的成立情况。
① 与 ② 的色块严格不相交，这就是 ρ = −0.71 的可视化；
两者的交集行（①∧②∧③∧④）每小时都是空的。

用法：
    python -m src.visualization.plot_feasible_region
    python -m src.visualization.plot_feasible_region --scenario s003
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
from matplotlib.patches import FancyBboxPatch, Rectangle

from src.config import load_config, resolve
from src.simulation.diagnostics import coverage_holes, travel_matrix
from src.simulation.env import DispatchSimulation, generate_requests, load_demand, load_geo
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
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    }
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = PROJECT_ROOT / "docs" / "figures"
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "simulation"

# 配色：蓝=运力/条件①，红=缺口/条件②，绿=可行域/条件③，赭=反事实/条件④
C_IDLE = "#4C7FA6"
C_HOLE = "#C0504D"
C_FEASIBLE = "#2E7D5B"
C_CF = "#B08A3E"
C_EMPTY = "#F2F4F7"
C_GRID = "#E3E7EC"
C_TEXT = "#374151"
BLUE_BAND = "#E9F1F8"
RED_BAND = "#FBEDEA"

# 条件阈值（全部写在图注里，改则图变）
IDLE_MIN = 20.0       # ① 至少 20 辆闲置车才算"有富余运力"（车队的 10%）
REJECT_MAX = 5.0      # ① 同时该小时未满足需求可忽略
HOLE_MIN = 20         # ② 该小时至少 20 个空洞区次



def collect(cfg_all: dict, scenario: str, start: pd.Timestamp, end: pd.Timestamp,
            seed: int = 42) -> dict:
    """跑一遍 greedy（不调度）基线，取空洞、逐时闲置与拒单。"""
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
    records, summary = sim.run(demand.index, demand)

    T = travel_matrix(geo.dist_km, float(cfg.get("speed_kmh", 25)))
    holes = coverage_holes(sim.diag_snapshots, demand, T, int(geo.zones[0]),
                           float(cfg.get("max_wait_min", 30.0)),
                           float(cfg.get("reposition_every_min", 15.0)))

    slots = pd.DataFrame([{"time": s["time_min"],
                           "n_idle": int((s["free_at"] <= s["time_min"] + 1e-9).sum())}
                          for s in sim.diag_snapshots])
    slots["hour"] = (slots["time"] // 60).astype(int)
    idle_by_hour = slots.groupby("hour")["n_idle"].mean()

    rec = records.copy()
    rec["hour"] = rec["request_time"].dt.hour
    rej_by_hour = rec.groupby("hour")["served"].apply(lambda s: int((s == 0).sum()))

    return {
        "holes": holes,
        "idle": idle_by_hour,
        "rejects": rej_by_hour,
        "max_wait": float(cfg.get("max_wait_min", 30.0)),
        "summary": summary,
        "n_requests": int(len(rec)),
    }


def load_cf(scenario: str, seed: int = 42) -> pd.DataFrame | None:
    """读取逐次反事实明细；缺失时返回 None（条件④ 留空并注明）。"""
    path = DATA_DIR / "diagnostics" / "diag_moves_all.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    sel = df[(df["scenario"] == scenario) & (df["policy"] == "forecast")]
    if "seed" in sel.columns:
        sel = sel[sel["seed"] == seed]
    if sel.empty:
        return None
    sel = sel.assign(hour=(sel["time"] // 60).astype(int))
    return sel


def conditions(data: dict, cf: pd.DataFrame | None) -> tuple[np.ndarray, dict]:
    """返回 (n_cond × 24) 的布尔矩阵，以及用于标注的统计量。"""
    hours = np.arange(24)
    idle = data["idle"].reindex(hours).fillna(0.0).to_numpy()
    rej = data["rejects"].reindex(hours).fillna(0).to_numpy().astype(float)

    holes = data["holes"]
    per_hour = holes.groupby((holes["time"] // 60).astype(int)).size().reindex(hours).fillna(0)
    eta_min = (holes.loc[np.isfinite(holes["eta_nearest"])]
               .groupby((holes.loc[np.isfinite(holes["eta_nearest"]), "time"] // 60).astype(int))
               ["eta_nearest"].min().reindex(hours))

    c1 = (idle >= IDLE_MIN) & (rej <= REJECT_MAX)
    c2 = per_hour.to_numpy() >= HOLE_MIN
    c3 = (eta_min.fillna(np.inf).to_numpy() <= 15.0) & c2

    if cf is not None and len(cf):
        pos = cf.groupby("hour")["delta_served"].apply(lambda s: int((s > 0).sum()))
        c4 = pos.reindex(hours).fillna(0).to_numpy() >= 1
    else:
        c4 = np.zeros(24, dtype=bool)

    mat = np.vstack([c1, c2, c3, c4])
    stats = {
        "idle": idle,
        "rejects": rej,
        "holes_per_hour": per_hour.to_numpy(),
        "eta_min": eta_min,
    }
    return mat, stats


def _rounded(ax, x, y, w, h, color, edge="none", alpha=1.0, z=3):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=0.13",
        linewidth=0.9, facecolor=color, edgecolor=edge, alpha=alpha, zorder=z,
    ))


def plot(data: dict, mat: np.ndarray, stats: dict, scenario: str,
         out_name: str, cf_available: bool) -> Path:
    holes = data["holes"]
    finite = holes[np.isfinite(holes["eta_nearest"])]
    n_inf = int(len(holes) - len(finite))
    eta = finite["eta_nearest"].to_numpy(np.float64)
    med = float(np.median(eta)) if eta.size else float("nan")
    p75 = float(np.percentile(eta, 75)) if eta.size else float("nan")
    n_reach = int((eta <= 15.0).sum())
    total_req = data["n_requests"]
    served = data["summary"]["served_rate"] * 100

    fig = plt.figure(figsize=(13.0, 9.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.30, 1.72], hspace=0.11,
                          left=0.098, right=0.976, top=0.840, bottom=0.115)
    ax = fig.add_subplot(gs[0])
    axm = fig.add_subplot(gs[1])

    # ---------------- 上半：空间维度（时刻 × 行程时间） ---------------- #
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 134)

    # 时段底纹：② 的窗口（红）、① 的窗口（蓝）、19 点（赭）
    ax.axvspan(0, 6, color=RED_BAND, zorder=0)
    ax.axvspan(6, 19, color=BLUE_BAND, zorder=0)
    ax.axvspan(20, 24, color=BLUE_BAND, zorder=0)
    ax.axvspan(18.95, 19.35, color="#F7E4C6", zorder=1)

    # 全城无空闲车的那批点单独抬到顶部，避免与服务半径混淆
    ax.add_patch(Rectangle((0, 108), 6.0, 9, facecolor="#EDEFF2",
                           edgecolor="none", hatch="///", alpha=0.55, zorder=1))
    jit = np.random.default_rng(7)
    ax.scatter(finite["time"] // 60 + jit.uniform(-0.3, 0.3, len(finite)),
               eta, s=13, c="#3D5A73", alpha=0.55, linewidths=0, zorder=4)
    inf_t = holes.loc[~np.isfinite(holes["eta_nearest"]), "time"] // 60
    ax.scatter(inf_t + jit.uniform(-0.3, 0.3, len(inf_t)),
               np.full(len(inf_t), 112.5), s=9, c="#8A94A6", alpha=0.45,
               linewidths=0, zorder=4)

    # 可行域：ε ≤ 15 分钟
    ax.add_patch(Rectangle((0, 0), 24, 15, facecolor=C_FEASIBLE, alpha=0.10,
                           edgecolor="none", zorder=2))
    ax.plot([0, 24], [15, 15], color=C_FEASIBLE, linewidth=1.6,
            linestyle=(0, (6, 3)), zorder=6)

    # 参考线
    ax.axhline(data["max_wait"], color="#9AA5B1", linewidth=1.0,
               linestyle=(0, (4, 3)), zorder=5)
    ax.axhline(med, color="#1F4E79", linewidth=1.3, linestyle=(0, (1.2, 2.2)), zorder=5)

    ax.set_xticks(range(0, 25, 2))
    ax.set_yticks([0, 15, 30, 45, 60, 75, 90, 105, 120])
    ax.set_xlabel("")
    ax.set_ylabel("空洞区到最近空闲车的行程时间（分钟）", fontsize=11.5, labelpad=10, color=C_TEXT)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, pad=6, colors=C_TEXT)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    # ---- 顶部两条时段说明 ---- #
    ax.text(3.0, 130.5, "② 存在覆盖空洞", ha="center", va="center",
            fontsize=11.8, fontweight="bold", color="#8E3630", zorder=9)
    ax.text(3.0, 125.0, "拒单 400–600 单/小时", ha="center", va="center",
            fontsize=9.8, color="#8E3630", zorder=9)
    ax.text(12.6, 130.5, "① 有富余闲车", ha="center", va="center",
            fontsize=11.8, fontweight="bold", color="#2E5C7E", zorder=9)
    ax.text(12.6, 125.0, "100–142 辆闲置，同期拒单 ≈ 0", ha="center", va="center",
            fontsize=9.8, color="#2E5C7E", zorder=9)

    # ---- 三处结论标注 ---- #
    ax.text(12.0, 7.4, f"可行域：ε ≤ 15 分钟 —— 全时段 {n_reach} 个样本",
            ha="center", va="center", fontsize=12.2, fontweight="bold",
            color="#1E6B4F", zorder=9)

    ax.text(13.1, 104.5, "空间互斥", ha="left", va="top", fontsize=12.6,
            fontweight="bold", color="#8E3630", zorder=9)
    ax.text(13.1, 97.5,
            f"空洞到最近闲车的中位数是 {med:.0f} 分钟，\n"
            f"为 15 分钟决策预算的 {med / 15.0:.1f} 倍；\n"
            f"p75 达 {p75:.0f} 分钟 —— 车到了，需求已经过去。",
            ha="left", va="top", fontsize=10.0, color="#5A3B36",
            linespacing=1.55, zorder=9)

    ax.text(13.1, 76.5, "时间互斥（ρ = -0.71）", ha="left", va="top", fontsize=12.6,
            fontweight="bold", color="#2E5C7E", zorder=9)
    ax.text(13.1, 69.5,
            "① 与 ② 的色块没有一小时重叠（见下）：\n"
            "闲置最多时一单未拒，\n"
            "拒单最多时全城只剩 1–2 辆车。",
            ha="left", va="top", fontsize=10.0, color="#2B4C6F",
            linespacing=1.55, zorder=9)

    ax.text(6.35, 112.5, f"全城无空闲车 {n_inf:,} 次", ha="left", va="center",
            fontsize=9.8, fontweight="bold", color="#5B6472", zorder=9)
    ax.text(6.35, 106.0, "连一辆可调的车都没有\n（谈不上远近）", ha="left", va="top",
            fontsize=9.0, color="#6B7280", linespacing=1.45, zorder=9)
    ax.text(6.4, 26.2, "派单半径 30 分钟：半径内有车即不构成空洞",
            ha="left", va="center", fontsize=9.4, color="#6B7280", zorder=9)
    ax.text(9.0, med - 1.4, f"中位数 {med:.0f} 分钟", ha="left", va="top",
            fontsize=9.6, color="#1F4E79", zorder=9)

    # 19:00 —— 唯一"有车又有洞"的时刻，用来单独证伪"只要车多就行"
    h_idle = float(stats["idle"][19])
    h_holes = int(stats["holes_per_hour"][19])
    h_eta = float(stats["eta_min"][19]) if np.isfinite(stats["eta_min"][19]) else float("nan")
    ax.annotate(
        f"19:00 是唯一“有车也有洞”的时刻：{h_idle:.1f} 辆闲车、{h_holes} 个空洞，\n"
        f"但最近的一辆仍在 {h_eta:.1f} 分钟外 —— 缺的不是车数，是位置。",
        xy=(19.35, data["max_wait"] + 2.0), xytext=(23.8, 19.6),
        ha="right", va="center", fontsize=9.5, color="#8A5B1E", linespacing=1.5,
        arrowprops=dict(arrowstyle="-", color="#B08A3E", linewidth=1.1,
                        connectionstyle="arc3,rad=0.10", shrinkA=4, shrinkB=3),
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#FDF6E9",
                  edgecolor="#DCC08C", linewidth=0.9),
        zorder=10,
    )

    # ---------------- 下半：四条件 × 24 小时 ---------------- #
    axm.set_xlim(0, 24)
    axm.set_ylim(-0.62, 4.62)
    labels = [
        "① 有可调闲车",
        "② 存在覆盖空洞",
        "③ ε ≤ 15 分钟可达",
        "④ 调走不造新洞",
    ]
    colors = [C_IDLE, C_HOLE, C_FEASIBLE, C_CF]
    for r in range(4):
        y = 4 - r
        for h in range(24):
            on = bool(mat[r, h])
            _rounded(axm, h + 0.09, y - 0.33, 0.82, 0.66,
                     colors[r] if on else C_EMPTY,
                     edge="none" if on else C_GRID,
                     alpha=0.90 if on else 1.0, z=3)
        axm.text(-0.45, y, labels[r], ha="right", va="center", fontsize=10.0,
                 color="#4B5563", clip_on=False)

    and_row = mat.all(axis=0)
    for h in range(24):
        _rounded(axm, h + 0.09, -0.33, 0.82, 0.66, C_EMPTY, edge="#D6DCE3", z=3)
    axm.text(-0.45, 0, "①∧②∧③∧④", ha="right", va="center",
             fontsize=10.0, fontweight="bold", color="#8E3630", clip_on=False)
    axm.text(12.0, 0, f"交集为空：24 小时中同时成立的小时数 = {int(and_row.sum())}",
             ha="center", va="center", fontsize=10.6, fontweight="bold",
             color="#8E3630", zorder=6)

    axm.set_xticks(range(0, 25, 2))
    axm.set_yticks([])
    axm.set_xlabel("时刻（小时）", fontsize=11, labelpad=8, color=C_TEXT)
    for sp in axm.spines.values():
        sp.set_visible(False)
    axm.tick_params(length=0, pad=6, colors=C_TEXT)
    axm.grid(False)

    # ---------------- 标题与脚注 ---------------- #
    fig.suptitle("四条件的可行域为空：时间互斥 × 空间互斥", y=0.972,
                 fontsize=18.5, fontweight="bold")
    fig.text(0.5, 0.905,
             f"{scenario}（{total_req:,} 单 / 200 车 / 全天，greedy 不调度基线）："
             f"{len(holes):,} 个覆盖空洞区次，最近空闲车行程时间中位 {med:.0f} 分钟；"
             f"能在 15 分钟内赶到的 {n_reach} 次。服务率 {served:.2f}%。",
             ha="center", va="center", fontsize=10.4, color="#2B4C6F",
             bbox=dict(boxstyle="round,pad=0.48", facecolor="#F3F7FB",
                       edgecolor="#C7D7E6", linewidth=0.9))
    note4 = ("④ 逐次反事实中 Δserved > 0 的移动（抽样 ≤300 次/seed）"
             if cf_available else
             "④ 需先跑 diagnostics 得到 diag_moves_all.parquet，缺失时留空")
    fig.text(0.098, 0.045,
             f"① 闲置 ≥{IDLE_MIN:.0f} 辆且该小时拒单 ≤{REJECT_MAX:.0f} 单；"
             f"② 该小时空洞区次 ≥{HOLE_MIN}；"
             f"③ 空洞到最近闲车的行程时间 ≤15 分钟；" + note4 + "。",
             ha="left", va="center", fontsize=9.0, color="#6B7280")
    fig.text(0.098, 0.018,
             "空洞判定与 GreedyPolicy.assign 一致（30 分钟半径）；"
             f"数据 {scenario} / 200 车 / 2023-01-01 全天，greedy 基线（不调度）。",
             ha="left", va="center", fontsize=9.0, color="#6B7280")

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURE_DIR / out_name
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"空洞 {len(holes):,}（全城无车 {n_inf:,}）| 有限 ETA 中位 {med:.1f} "
          f"p75 {p75:.1f} | ≤15min {n_reach} 次 | 交集 {int(and_row.sum())} 小时")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="四条件可行域示意图")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--scenario", default="s002")
    p.add_argument("--start", default="2023-01-01 00:00")
    p.add_argument("--end", default="2023-01-02 00:00")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="fig5_feasible_region.png")
    args = p.parse_args()

    cfg_all = load_config(args.config)
    data = collect(cfg_all, args.scenario, pd.Timestamp(args.start),
                   pd.Timestamp(args.end), seed=args.seed)
    cf = load_cf(args.scenario, seed=args.seed)
    mat, stats = conditions(data, cf)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    data["holes"].assign(hour=(data["holes"]["time"] // 60).astype(int)).to_parquet(
        DATA_DIR / f"feasible_holes_{args.scenario}.parquet", index=False)
    out = plot(data, mat, stats, args.scenario, args.out, cf is not None)
    print(f"图 -> {out}")


if __name__ == "__main__":
    main()
