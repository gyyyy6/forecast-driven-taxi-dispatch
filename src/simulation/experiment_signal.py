"""信号质量对照实验：模型预测 vs 完美信息，在**同一请求流**下比较。

要回答的问题
------------
评审提出一个合理的担忧：现有仿真里预调度只有 +0.09pp，可能是因为预测端
-4.4% 的峰值低估吃掉了收益；"预测修好后结论可能要重写"。

本实验把这个通道一次性关掉：订单流完全由真实需求面板生成（两臂逐位相同），
唯一变量是喂给策略的信号。

    greedy  不预调度（下界参照）
    model   模型预测（pred_test.parquet × 需求缩放比）—— 有真实误差与偏差
    oracle  真实需求本身（MAE = 0，零偏差、零滞后）—— 精度通道的**上界**

若 oracle 相对 greedy 仍不显著，则"把预测做得更准"不可能救回预调度；
若 oracle 显著为正，则问题确实在预测端，需要重跑全部仿真结论。

用法
----
    python -m src.simulation.experiment_signal --suite s002,s003 --seeds 8 \
        --start "2023-01-27 08:15" --end "2023-01-29 08:15"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ensure_parent, load_config, make_logger, resolve
from src.simulation.diagnostics import load_wide
from src.simulation.env import (
    DispatchSimulation,
    generate_requests,
    load_geo,
)
from src.simulation.policy import make_policy

log = make_logger("exp_signal")

SCENARIOS = {"s002": 0.02, "s003": 0.03}


def _align(sig: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """把信号对齐到请求流的索引与列，缺的补 0。"""
    return sig.reindex(index=ref.index, columns=ref.columns).fillna(0.0)


def run(cfg_all: dict, scenario: str, start: pd.Timestamp, end: pd.Timestamp,
        seeds: list[int], pred_path: Path) -> pd.DataFrame:
    cfg = dict(cfg_all["simulation"])
    scale = SCENARIOS[scenario]
    horizon = (end - start).total_seconds() / 60.0
    geo = load_geo(cfg_all["paths"]["zone_centroids"], 1, 263)

    # 订单流：真实需求面板 × 场景缩放比
    truth = load_wide(resolve(cfg_all["paths"]["panel"]), "demand", start, end, 1, 263) * scale
    # 信号：模型预测 × 同一缩放比（保留模型自身的偏差，这正是要检验的对象）
    pred = load_wide(pred_path, "predicted_demand", start, end, 1, 263) * scale
    pred = _align(pred, truth)

    rows: list[dict] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        requests = generate_requests(truth, rng)
        first = truth.iloc[:4].sum(axis=0).to_numpy(np.float64)
        initial = rng.choice(geo.zones, size=int(cfg.get("n_vehicles", 200)),
                             p=first / first.sum())

        arms = [("greedy", None), ("model", pred), ("oracle", truth)]
        for arm, signal in arms:
            policy = make_policy("greedy" if arm == "greedy" else "forecast", **cfg)
            sim = DispatchSimulation(requests, initial, geo, policy, cfg, start, horizon)
            _, summ = sim.run(truth.index, signal if signal is not None else truth)
            rows.append({
                "scenario": scenario, "seed": seed, "arm": arm,
                "served_rate": summ["served_rate"],
                "moves": len(sim.reposition_events),
                "deadhead_km": summ.get("deadhead_km", np.nan),
                "p90_wait_min": summ.get("p90_wait_min", np.nan),
                "n_requests": len(requests),
                "mae_signal": float(np.abs(pred - truth).to_numpy().mean()) if arm == "model" else 0.0,
            })
        log.info("%s seed=%d 完成", scenario, seed)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="信号质量对照（model vs oracle）")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--suite", default="s002,s003")
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--start", default="2023-01-27 08:15")
    p.add_argument("--end", default="2023-01-29 08:15")
    p.add_argument("--pred", default=None)
    p.add_argument("--out-dir", default="data/processed/simulation/signal_quality")
    args = p.parse_args()

    cfg_all = load_config(args.config)
    pred_path = resolve(args.pred or f"{cfg_all['paths']['prediction_dir']}/pred_test.parquet")
    if not Path(pred_path).exists():
        raise SystemExit(f"预测文件不存在: {pred_path}（先跑 train_lgbm / predict）")
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)

    frames = [run(cfg_all, sc.strip(), start, end, list(range(args.seeds)), Path(pred_path))
              for sc in args.suite.split(",") if sc.strip()]
    df = pd.concat(frames, ignore_index=True)

    out_dir = ensure_parent(Path(args.out_dir) / "placeholder.parquet").parent
    df.to_parquet(out_dir / "signal_quality.parquet", index=False)

    print("\n=== 信号质量对照（订单流两臂逐位相同，唯一变量是信号）===")
    for sc, g in df.groupby("scenario"):
        pivot = g.pivot_table(index="seed", columns="arm", values="served_rate")
        base = pivot["greedy"]
        print(f"\n[{sc}] 服务率（{len(pivot)} seeds）")
        for arm in ["greedy", "model", "oracle"]:
            d = (pivot[arm] - base) * 100
            t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if d.std(ddof=1) > 0 else np.nan
            print(f"  {arm:7s} {pivot[arm].mean()*100:6.2f}%  Δ={d.mean():+.3f}pp  "
                  f"t={t:+.2f}  正号 {int((d>0).sum())}/{len(d)}")
        gap = (pivot["oracle"] - pivot["model"]) * 100
        print(f"  精度通道总价值（oracle − model）= {gap.mean():+.3f}pp "
              f"(t={gap.mean()/(gap.std(ddof=1)/np.sqrt(len(gap))):+.2f})")
        print(f"  移动次数/天: " + ", ".join(
            f"{a}={g[g.arm==a]['moves'].mean():.0f}" for a in ["greedy", "model", "oracle"]))
    print(f"\n明细 -> {out_dir}")


if __name__ == "__main__":
    main()
