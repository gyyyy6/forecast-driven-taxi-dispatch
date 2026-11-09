"""实验：绝对边际调度器（marginal）vs 现规则（forecast）vs 不调度（greedy）。

回答两个问题：
1. 把决策口径从"需求/供给比"换成"预期净增单数"、并把操作量压到几十次，
   能不能把符号从负扳回正？能拿回 Oracle 上界的几成？
2. 若把信号换成**无空间信息**（每个区都给同一个均值），结果会不会变？
   如果不变，说明在这个场景里空间信息也不是杠杆 —— 这是"信息不是瓶颈"
   的第二个独立证据（第一个是 MAE=0 的完美信息臂）。

用法：
    # 主实验：3 臂 × 2 场景 × 8 seed
    python -m src.simulation.experiment_marginal --suite s002,s003 --seeds 8

    # 加阈值扫描（每步最多 1 辆，阈值 0.4/0.6/0.8）
    python -m src.simulation.experiment_marginal --suite s002,s003 --seeds 8 \
        --thresholds 0.4,0.6,0.8 --max-moves 1

    # 加"无空间信息"对照
    python -m src.simulation.experiment_marginal --suite s002,s003 --seeds 8 --no-signal
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, resolve
from src.simulation.diagnostics import _build_requests, _scale_from_name, load_wide
from src.simulation.env import DispatchSimulation, load_geo
from src.simulation.policy import make_policy

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = PROJECT_ROOT / "data" / "processed" / "simulation" / "marginal"


def _fixture(scenario: str) -> Path:
    return resolve(f"data/processed/simulation/fixture_pred_day_{scenario}.parquet")


def _uniform_signal(signal: pd.DataFrame) -> pd.DataFrame:
    """把信号抹平成"每个区都一样"，只保留总量与时间形状。"""
    flat = signal.to_numpy(np.float64)
    mean_per_zone = flat.sum(axis=1, keepdims=True) / max(flat.shape[1], 1)
    return pd.DataFrame(
        np.repeat(mean_per_zone, flat.shape[1], axis=1),
        index=signal.index,
        columns=signal.columns,
    )


def run_arm(
    cfg_all: dict,
    request_demand: pd.DataFrame,
    signal: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    policy_name: str,
    policy_kwargs: dict,
    seed: int,
    zone_min: int = 1,
    zone_max: int = 263,
) -> dict:
    """跑一条臂：请求流由 request_demand 生成，策略信号读 signal。"""
    cfg = dict(cfg_all.get("simulation", {}))
    horizon = (end - start).total_seconds() / 60.0
    geo = load_geo(cfg_all["paths"]["zone_centroids"], zone_min, zone_max)

    requests = _build_requests(request_demand, seed)
    rng = np.random.default_rng(seed)
    first = request_demand.iloc[: min(4, len(request_demand))].sum(axis=0).to_numpy(np.float64)
    w = first / first.sum() if first.sum() > 0 else np.full(len(first), 1.0 / len(first))
    initial = rng.choice(geo.zones, size=int(cfg.get("n_vehicles", 200)), p=w)

    policy = make_policy(policy_name, **{**cfg, **policy_kwargs})
    sim = DispatchSimulation(requests, initial, geo, policy, cfg, start, horizon)
    _, summary = sim.run(signal.index, signal)

    return {
        "policy": policy_name,
        "served_rate": float(summary["served_rate"]),
        "moves": int(len(sim.reposition_events)),
        "deadhead_km": float(summary["deadhead_km"]),
        "avg_wait_min": float(summary["avg_wait_min"]),
        "p90_wait_min": float(summary["p90_wait_min"]),
        "total_requests": int(summary["total_requests"]),
    }


def build_arms(thresholds: list[float], max_moves: list[int], no_signal: bool) -> list[dict]:
    """待跑的臂。``marginal`` 默认用 policy 里的默认阈值。"""
    arms = [
        {"label": "greedy", "policy": "greedy", "kwargs": {}, "signal": "model"},
        {"label": "forecast", "policy": "forecast", "kwargs": {}, "signal": "model"},
        {"label": "marginal", "policy": "marginal", "kwargs": {}, "signal": "model"},
    ]
    grid = list(product(thresholds, max_moves)) if thresholds or max_moves else []
    for thr, mps in grid:
        kw = {}
        if thr is not None:
            kw["min_net_gain"] = float(thr)
        if mps is not None:
            kw["max_moves_per_step"] = int(mps)
        label = "marginal" + "".join(
            f"_{k}{v}" for k, v in (("thr", thr), ("mps", mps)) if v is not None
        )
        arms.append({"label": label, "policy": "marginal", "kwargs": kw, "signal": "model"})
    if no_signal:
        arms.append(
            {"label": "marginal_nosig", "policy": "marginal", "kwargs": {}, "signal": "uniform"}
        )
    return arms


def paired_stats(df: pd.DataFrame, baseline: str = "greedy") -> pd.DataFrame:
    """按 (场景, seed) 配对，比较各臂与基线的服务率差。"""
    rows = []
    for scenario, g in df.groupby("scenario", sort=False):
        base = g[g["arm"] == baseline].set_index("seed")["served_rate"]
        for arm, ga in g.groupby("arm", sort=False):
            if arm == baseline:
                continue
            cur = ga.set_index("seed")["served_rate"]
            common = base.index.intersection(cur.index)
            d = (cur.loc[common] - base.loc[common]).to_numpy(np.float64) * 100.0
            n = len(d)
            mean = float(d.mean()) if n else float("nan")
            sd = float(d.std(ddof=1)) if n > 1 else float("nan")
            t = mean / (sd / np.sqrt(n)) if n > 1 and sd > 0 else float("nan")
            rows.append(
                {
                    "scenario": scenario,
                    "arm": arm,
                    "n": n,
                    "delta_pp": round(mean, 3),
                    "sd_pp": round(sd, 3) if np.isfinite(sd) else np.nan,
                    "t": round(t, 2) if np.isfinite(t) else np.nan,
                    "worse": int((d < 0).sum()),
                    "moves": round(float(ga["moves"].mean()), 1),
                    "served_rate": round(float(ga["served_rate"].mean()) * 100, 3),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="绝对边际调度器对比实验")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--suite", default="s002,s003")
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--seed0", type=int, default=42)
    p.add_argument("--start", default="2023-01-01 00:00")
    p.add_argument("--end", default="2023-01-02 00:00")
    p.add_argument("--thresholds", default="",
                   help="逗号分隔的 min_net_gain 扫描值，留空则不扫")
    p.add_argument("--max-moves", default="",
                   help="逗号分隔的 max_moves_per_step 扫描值，留空则不扫")
    p.add_argument("--no-signal", action="store_true",
                   help="加一条'同规则 + 无空间信息'的对照臂")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = p.parse_args()

    cfg_all = load_config(args.config)
    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end)
    scenarios = [s.strip() for s in args.suite.split(",") if s.strip()]
    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]
    max_moves = [int(x) for x in args.max_moves.split(",") if x.strip()]
    arms = build_arms(thresholds, max_moves, args.no_signal)

    rows = []
    for scenario in scenarios:
        scale = _scale_from_name(scenario)
        # 订单流用真实面板抽稀；fixture 已按 scale 生成，信号不能再乘一次
        request_demand = load_wide(resolve("data/processed/sample_day.parquet"),
                                   "demand", start, end, 1, 263, scale=scale)
        signal_model = load_wide(_fixture(scenario), "predicted_demand",
                                 start, end, 1, 263, scale=1.0)
        signals = {"model": signal_model, "uniform": _uniform_signal(signal_model)}

        for seed in range(args.seed0, args.seed0 + args.seeds):
            for arm in arms:
                r = run_arm(cfg_all, request_demand, signals[arm["signal"]], start, end,
                            arm["policy"], arm["kwargs"], seed)
                r.update({"scenario": scenario, "arm": arm["label"], "seed": seed,
                          "demand_scale": scale})
                rows.append(r)
            base = next(x for x in rows if x["scenario"] == scenario and x["seed"] == seed
                        and x["arm"] == "greedy")
            print(f"  {scenario} seed={seed} greedy {base['served_rate']*100:.2f}% | "
                  + " ".join(f"{x['arm']}={x['served_rate']*100:.2f}%/{x['moves']}"
                             for x in rows
                             if x["scenario"] == scenario and x["seed"] == seed
                             and x["arm"] != "greedy"))

    df = pd.DataFrame(rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "marginal_runs.parquet", index=False)
    stats = paired_stats(df)
    stats.to_parquet(out_dir / "marginal_paired.parquet", index=False)

    print("\n== 配对差（相对 greedy，pp；负=更差）==")
    print(stats.to_string(index=False))
    print(f"\n明细 -> {out_dir}")


if __name__ == "__main__":
    main()
