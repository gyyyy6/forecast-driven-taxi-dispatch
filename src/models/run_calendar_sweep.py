"""日历组逐列剥离：检验 A7 的 1.15pp 是"组效应"还是"少数列在扛"。

背景
----
C3 消融里 A7 一次删掉 9 个日历列（val WAPE +1.15pp），A6 只删 1 个 zone_id
（+0.28pp），据此得出"日历比 zone_id 更不可替代"。这个比较混了维度效应。

本脚本在**同一折**上把 9 个日历列逐列删一遍，回答：
    - 若单列 Δ 都很小（~0.1pp），说明 1.15pp 是冗余下的组效应；
    - 若某一列独自贡献 ~1pp，说明"组效应"其实是单列在扛。

同时给出按列归一化的对照：
    单列 zone_id 的代价 vs 单列日历的平均代价。

用法
----
    python -m src.models.run_calendar_sweep --fold last
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ensure_parent, load_config, make_logger, resolve
from src.models.common import save_json, time_split_bounds
from src.models.cv_eval import BASE_PARAMS, FEATURE_SETS, make_folds, run_arm

log = make_logger("cal_sweep")

CAL = ["hour", "minute", "dow", "is_weekend", "is_holiday",
       "hour_sin", "hour_cos", "dow_sin", "dow_cos"]


def main() -> None:
    p = argparse.ArgumentParser(description="日历列逐列剥离")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--features", default=None)
    p.add_argument("--fold", default="last", choices=["last", "first"])
    p.add_argument("--n-estimators", type=int, default=4000)
    p.add_argument("--out-dir", default="data/processed/experiments/calendar_sweep")
    args = p.parse_args()

    cfg = load_config(args.config)
    scfg = cfg.get("split", {})
    df = pd.read_parquet(resolve(args.features or cfg["paths"]["features"]))
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["zone_id"] = df["zone_id"].astype("category")

    _, val_end = time_split_bounds(df["timestamp"], scfg.get("train", 0.70),
                                   scfg.get("val", 0.15))
    ts = pd.DatetimeIndex(np.sort(df["timestamp"].unique()))
    folds = make_folds(ts, val_end, 4, 3.5, 10.0)
    fold = folds[-1] if args.fold == "last" else folds[0]
    log.info("使用 %s", fold.describe())

    full = [c for c in FEATURE_SETS["a4"] if c in df.columns]
    params = {"objective": "regression_l1"}

    arms: list[tuple[str, list[str]]] = [("A4_baseline", full)]
    for c in CAL:
        arms.append((f"drop_{c}", [x for x in full if x != c]))
    arms.append(("drop_zone_id", [x for x in full if x != "zone_id"]))
    # 维度匹配对照：非日历列共 8 个，整组删掉
    non_cal = [c for c in full if c not in CAL and c != "zone_id"]
    arms.append((f"drop_{len(non_cal)}_lag_cols", [x for x in full if x not in non_cal]))

    rows: list[dict] = []
    for name, feats in arms:
        r = run_arm(df, feats, params, 42, [fold], args.n_estimators, 100)[0]
        rows.append({"arm": name, "n_features": len(feats), "mae": r["mae"],
                     "wape": r["wape"], "best_iter": r["best_iter"]})
        log.info("%-18s n=%2d MAE=%.4f WAPE=%.2f%%", name, len(feats), r["mae"], r["wape"] * 100)

    out = pd.DataFrame(rows)
    base = out.loc[out.arm == "A4_baseline"].iloc[0]
    out["d_mae"] = out["mae"] - base["mae"]
    out["d_wape_pp"] = (out["wape"] - base["wape"]) * 100

    print(f"\n=== 日历逐列剥离（{fold.describe()}）===")
    print(out[["arm", "n_features", "mae", "wape", "d_mae", "d_wape_pp"]]
          .round(4).to_string(index=False))

    cal_rows = out[out.arm.str.startswith("drop_") & out.arm.isin([f"drop_{c}" for c in CAL])]
    zone = out.loc[out.arm == "drop_zone_id", "d_wape_pp"].iloc[0]
    lag = out[out.arm.str.startswith("drop_8")]["d_wape_pp"].iloc[0]
    summary = {
        "fold": fold.describe(),
        "calendar_columns": int(len(cal_rows)),
        "calendar_group_drop_pp": float(cal_rows["d_wape_pp"].sum()),
        "calendar_single_mean_pp": float(cal_rows["d_wape_pp"].mean()),
        "calendar_single_max_pp": float(cal_rows["d_wape_pp"].max()),
        "calendar_single_argmax": str(cal_rows.loc[cal_rows["d_wape_pp"].idxmax(), "arm"]),
        "zone_id_single_pp": float(zone),
        "lag_group_drop_pp": float(lag),
        "note": "按列归一化：zone_id 单列代价 vs 日历单列平均代价",
    }
    save_json(summary, ensure_parent(Path(args.out_dir) / "placeholder.json").parent / "summary.json")
    out.to_parquet(ensure_parent(Path(args.out_dir) / "placeholder.json").parent / "sweep.parquet",
                   index=False)
    print(f"\n日历单列平均 Δ = {summary['calendar_single_mean_pp']:+.3f}pp "
          f"（最大 {summary['calendar_single_max_pp']:+.3f}pp，{summary['calendar_single_argmax']}）")
    print(f"zone_id 单列 Δ = {zone:+.3f}pp | 滞后组（{len(non_cal)} 列）Δ = {lag:+.3f}pp")
    print(f"-> 输出 {args.out_dir}")


if __name__ == "__main__":
    main()
