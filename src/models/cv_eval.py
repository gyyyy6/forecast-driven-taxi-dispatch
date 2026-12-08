"""Rolling-origin 交叉验证 + 配对显著性检验（LightGBM）。

为什么需要这个脚本
------------------
项目此前的所有结论都来自**单折 70/15/15 的一次 holdout**：一条测试窗口、
一个随机种子。A1~A4 的差异 ≤0.09pp、调参 0.21pp、L1/L2 方向反转，全部落在
单窗口噪声里，无法区分"真实提升"与"抽样波动"。

本脚本在**训练+验证区间内部**做 expanding-window 的 rolling-origin CV，
测试集（最后 15%）完全不参与，保证"测试集只用一次"的纪律不被破坏。
每个折用独立的内部验证段做早停，折与折之间不共享模型。

显著性
------
- 主口径：按天做 block bootstrap（一天是一个 block，保留日内与空间相关性），
  对"臂 A − 臂 B"的逐日 MAE 差做重采样，给出 95% CI 与 P(Δ<0)。
- 辅口径：逐日配对 t 检验（仅作参考，日间自相关会让它偏乐观）。

用法
----
    # 先看折的边界，不训练
    python -m src.models.cv_eval --dry-run

    # E0（A2 + L1）vs Tweedie(1.2)，4 折，每折 4 天测试
    python -m src.models.cv_eval --arms e0,tweedie --folds 4 --test-days 3.5

    # 追加种子噪声基线：同一配置换 seed 再跑一遍
    python -m src.models.cv_eval --arms e0,e0_seed43 --folds 4
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import ensure_parent, load_config, make_logger, resolve
from src.models.common import regression_metrics, save_json, time_split_bounds

log = make_logger("cv_eval")

# --------------------------------------------------------------------------- #
# 特征集与臂的定义
# --------------------------------------------------------------------------- #
CALENDAR = ["hour", "minute", "dow", "is_weekend", "is_holiday",
            "hour_sin", "hour_cos", "dow_sin", "dow_cos"]

# slot96 与空间特征（由 src/features/build_spatial_features.py 生成）
# 注意：slot_sin 与 hour_sin 的相关系数实测 0.993，属于"替换"关系而非"叠加"，
# 所以 spatial 臂显式减掉 hour_sin/hour_cos，避免喂进两列几乎共线的特征。
SPATIAL = ["slot_sin", "slot_cos", "city_lag_1",
           "nbr_lag_1", "nbr_lag_4", "nbr_lag_96"]

FEATURE_SETS: dict[str, list[str]] = {
    # A2：C3 消融的推荐组，15 列
    "a2": ["zone_id"] + CALENDAR + ["lag_1", "lag_2", "lag_4", "lag_8", "lag_96"],
    # A4：完整 18 列（含 lag_672 与滚动均值）
    "a4": ["zone_id"] + CALENDAR + ["lag_1", "lag_2", "lag_4", "lag_8", "lag_96",
                                    "lag_672", "roll_mean_4", "roll_mean_96"],
    # A2 + slot96（替换 hour 正余弦）+ 全市/邻域滞后
    "a2_spatial": (["zone_id"]
                   + [c for c in CALENDAR if c not in ("hour_sin", "hour_cos")]
                   + ["lag_1", "lag_2", "lag_4", "lag_8", "lag_96"]
                   + SPATIAL),
    # 对照：只加不清（保留 hour 正余弦），检验"替换"是否真的比"叠加"好
    "a2_spatial_add": (["zone_id"] + CALENDAR
                       + ["lag_1", "lag_2", "lag_4", "lag_8", "lag_96"]
                       + SPATIAL),
}

BASE_PARAMS = {
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_child_samples": 100,
    "colsample_bytree": 0.8,
    "subsample": 1.0,
    "subsample_freq": 1,
    "reg_alpha": 0.0,
    "reg_lambda": 0.0,
    "metric": "mae",
    "verbose": -1,
    "n_jobs": -1,
    "device_type": "cpu",
}

ARMS: dict[str, dict] = {
    "e0": {"label": "E0 A2+L1（现有最优）", "features": "a2",
           "params": {"objective": "regression_l1"}},
    "e0_seed43": {"label": "E0 换种子（噪声基线）", "features": "a2",
                  "params": {"objective": "regression_l1"}, "seed": 43},
    "tweedie": {"label": "A2+Tweedie(1.2)", "features": "a2",
                "params": {"objective": "tweedie", "tweedie_variance_power": 1.2}},
    "l2": {"label": "A2+L2", "features": "a2",
           "params": {"objective": "regression_l2"}},
    "a4_l1": {"label": "A4+L1（完整特征）", "features": "a4",
              "params": {"objective": "regression_l1"}},
    # ---- 评审 §4.2：slot96 + 空间特征 ----
    "spatial": {"label": "A2+slot96+空间（替换 hour 正余弦）", "features": "a2_spatial",
                "params": {"objective": "regression_l1"}},
    "spatial_add": {"label": "A2+slot96+空间（保留 hour 正余弦）", "features": "a2_spatial_add",
                    "params": {"objective": "regression_l1"}},
    "spatial_tw": {"label": "A2+slot96+空间+Tweedie(1.2)", "features": "a2_spatial",
                   "params": {"objective": "tweedie", "tweedie_variance_power": 1.2}},
}


@dataclass
class Fold:
    idx: int
    train_start: pd.Timestamp
    val_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def describe(self) -> str:
        return (f"fold{self.idx}: train [{self.train_start:%m-%d %H:%M}, "
                f"{self.val_start:%m-%d %H:%M}) | val [{self.val_start:%m-%d %H:%M}, "
                f"{self.test_start:%m-%d %H:%M}) | test [{self.test_start:%m-%d %H:%M}, "
                f"{self.test_end:%m-%d %H:%M})")


def make_folds(timestamps: pd.DatetimeIndex, cv_end: pd.Timestamp, n_folds: int,
               test_days: float, min_train_days: float) -> list[Fold]:
    """在 [首时刻, cv_end) 内构造 expanding-window 折。

    第 k 折的测试段紧接第 k-1 折之后，训练段从数据起点扩张到该折的验证段之前，
    验证段固定为测试段之前的 1 天（只用于早停）。
    """
    start = pd.Timestamp(timestamps.min())
    span_days = (cv_end - start).total_seconds() / 86400.0
    need = min_train_days + n_folds * test_days
    if span_days < need:
        raise ValueError(
            f"可用区间 {span_days:.1f} 天 < 需要的 {need:.1f} 天"
            f"（min_train={min_train_days} + {n_folds}×{test_days}），请减少折数"
        )
    # 从末端往前排，保证最后一折的测试段贴着 cv_end
    folds: list[Fold] = []
    for k in range(n_folds):
        test_end = cv_end - pd.Timedelta(days=test_days * (n_folds - 1 - k))
        test_start = test_end - pd.Timedelta(days=test_days)
        val_start = test_start - pd.Timedelta(days=1)
        folds.append(Fold(idx=k + 1, train_start=start, val_start=val_start,
                          test_start=test_start, test_end=test_end))
    if (folds[0].val_start - start).total_seconds() / 86400.0 < min_train_days:
        raise ValueError("第一折的训练段过短，请减少折数或缩短 test_days")
    return folds


def run_arm(df: pd.DataFrame, feats: list[str], params: dict, seed: int,
            folds: list[Fold], n_estimators: int, esr: int) -> list[dict]:
    """跑一个臂的所有折，返回逐折、逐日的记录。"""
    rows: list[dict] = []
    ts = df["timestamp"]
    for f in folds:
        tr = df[(ts >= f.train_start) & (ts < f.val_start)]
        va = df[(ts >= f.val_start) & (ts < f.test_start)]
        te = df[(ts >= f.test_start) & (ts < f.test_end)]
        if min(len(tr), len(va), len(te)) == 0:
            raise ValueError(f"{f.describe()} 存在空集合")

        p = {**BASE_PARAMS, **params, "seed": seed}
        dtrain = lgb.Dataset(tr[feats], label=tr["demand"], free_raw_data=True)
        dval = lgb.Dataset(va[feats], label=va["demand"], reference=dtrain, free_raw_data=True)
        booster = lgb.train(
            p, dtrain, num_boost_round=n_estimators,
            valid_sets=[dval], valid_names=["val"],
            callbacks=[lgb.early_stopping(esr, verbose=False)],
        )
        best = int(booster.best_iteration or booster.current_iteration())
        pred = booster.predict(te[feats], num_iteration=best)

        m = regression_metrics(te["demand"].to_numpy(), pred)
        day = te["timestamp"].dt.floor("D")
        per_day = (
            pd.DataFrame({"day": day.to_numpy(), "ae": np.abs(pred - te["demand"].to_numpy())})
            .groupby("day")["ae"].mean()
        )
        # 键转成字符串，便于写 JSON 与跨折对齐
        per_day_map = {pd.Timestamp(d).strftime("%Y-%m-%d"): float(v) for d, v in per_day.items()}
        log.info("  fold%d: MAE=%.4f WAPE=%.2f%% best_iter=%d n_test=%d",
                 f.idx, m["mae"], m["wape"] * 100, best, len(te))
        rows.append({
            "fold": f.idx, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
            "best_iter": best, "mae": m["mae"], "rmse": m["rmse"],
            "wape": m["wape"], "bias": float((pred - te["demand"].to_numpy()).mean()),
            "per_day": per_day_map,
        })
    return rows


def block_bootstrap(deltas: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict:
    """对逐日差值做 bootstrap，返回均值、95% CI 与 P(Δ<0)。"""
    d = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    return {
        "mean": float(d.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "p_better": float((means < 0).mean()),   # Δ = arm − baseline < 0 即更优
        "n_days": int(d.size),
    }


def paired_t(deltas: np.ndarray) -> dict:
    from scipy import stats
    d = np.asarray(deltas, dtype=np.float64)
    t, p = stats.ttest_rel(np.zeros_like(d), d)  # 单样本：Δ 是否显著非零
    return {"t": float(t), "p": float(p)}


def collect_deltas(per_arm: dict[str, list[dict]], baseline: str, arm: str) -> np.ndarray:
    """按天对齐两个臂，返回逐日 MAE 差（arm − baseline）。"""
    b = {r["fold"]: r["per_day"] for r in per_arm[baseline]}
    a = {r["fold"]: r["per_day"] for r in per_arm[arm]}
    out: list[float] = []
    for fold in sorted(a):
        for day, v in a[fold].items():
            if day in b.get(fold, {}):
                out.append(float(v - b[fold][day]))
    return np.asarray(out)


def main() -> None:
    p = argparse.ArgumentParser(description="Rolling-origin CV + 配对显著性检验")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--features", default=None)
    p.add_argument("--arms", default="e0,tweedie")
    p.add_argument("--baseline", default=None, help="配对基准臂，默认第一个")
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--test-days", type=float, default=3.5)
    p.add_argument("--min-train-days", type=float, default=10.0)
    p.add_argument("--n-estimators", type=int, default=4000)
    p.add_argument("--esr", type=int, default=100)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out-dir", default="data/processed/experiments/cv")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config)
    scfg = cfg.get("split", {})
    feats_path = resolve(args.features or cfg["paths"]["features"])
    df = pd.read_parquet(feats_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["zone_id"] = df["zone_id"].astype("category")

    # 只在 train+val 内做 CV；测试集完全不参与
    _, val_end = time_split_bounds(df["timestamp"], scfg.get("train", 0.70), scfg.get("val", 0.15))
    ts = pd.DatetimeIndex(np.sort(df["timestamp"].unique()))
    folds = make_folds(ts, val_end, args.folds, args.test_days, args.min_train_days)

    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in arm_names if a not in ARMS]
    if unknown:
        raise SystemExit(f"未知臂 {unknown}，可选：{list(ARMS)}")
    base = args.baseline or arm_names[0]

    log.info("CV 区间：%s ~ %s（测试集起点 %s，不参与）",
             ts.min(), val_end, val_end)
    for f in folds:
        log.info("  %s", f.describe())
    if args.dry_run:
        for a in arm_names:
            spec = ARMS[a]
            log.info("臂 %s：%s | 特征 %d 列 | %s",
                     a, spec["label"], len(FEATURE_SETS[spec["features"]]), spec["params"])
        return

    per_arm: dict[str, list[dict]] = {}
    for a in arm_names:
        spec = ARMS[a]
        feats = [c for c in FEATURE_SETS[spec["features"]] if c in df.columns]
        missing = set(FEATURE_SETS[spec["features"]]) - set(feats)
        if missing:
            hint = ""
            if missing & set(SPATIAL):
                hint = ("\n该臂需要 slot96/空间特征，请改用 --features "
                        "data/processed/features_spatial.parquet"
                        "（先生成：python -m src.features.build_spatial_features）")
            raise SystemExit(f"臂 {a} 的特征表缺少 {sorted(missing)}，当前表 {feats_path}{hint}")
        seed = args.seed if args.seed is not None else int(spec.get("seed", cfg.get("project", {}).get("seed", 42)))
        log.info("=== 臂 %s（%s），seed=%d，%d 特征 ===", a, spec["label"], seed, len(feats))
        per_arm[a] = run_arm(df, feats, spec["params"], seed, folds,
                             args.n_estimators, args.esr)

    # ---- 汇总 ----
    summary: dict = {"generated_at": datetime.now().isoformat(timespec="seconds"),
                     "cv_end": str(val_end), "folds": [f.describe() for f in folds],
                     "baseline": base, "arms": {}}
    for a, rows in per_arm.items():
        maes = np.array([r["mae"] for r in rows])
        wapes = np.array([r["wape"] for r in rows])
        summary["arms"][a] = {
            "label": ARMS[a]["label"],
            "mae_mean": float(maes.mean()), "mae_std": float(maes.std(ddof=1)),
            "wape_mean": float(wapes.mean()), "wape_std": float(wapes.std(ddof=1)),
            "folds": rows,
        }
    for a in arm_names:
        if a == base:
            continue
        d = collect_deltas(per_arm, base, a)
        summary["arms"][a]["vs_baseline"] = {
            "delta_mae": block_bootstrap(d), "paired_t": paired_t(d),
            "delta_mae_mean_per_fold": float(np.mean(
                [r["mae"] for r in per_arm[a]]) - np.mean([r["mae"] for r in per_arm[base]])),
        }

    out_dir = ensure_parent(Path(args.out_dir) / "placeholder.json").parent
    save_json(summary, out_dir / "cv_summary.json")
    rows = [{"arm": a, **{k: r[k] for k in ("fold", "mae", "rmse", "wape", "bias",
                                            "best_iter", "n_train", "n_test")}}
            for a, rr in per_arm.items() for r in rr]
    pd.DataFrame(rows).to_parquet(out_dir / "cv_folds.parquet", index=False)

    print("\n=== CV 汇总（train+val 内 rolling-origin，测试集未参与）===")
    for a in arm_names:
        s = summary["arms"][a]
        line = f"{a:12s} {s['label'][:22]:24s} MAE {s['mae_mean']:.4f} ± {s['mae_std']:.4f}"
        if "vs_baseline" in s:
            b = s["vs_baseline"]["delta_mae"]
            line += (f" | Δ {b['mean']:+.4f} [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]"
                     f" P(更优)={b['p_better']:.2f}")
        print(line)
    print(f"\n明细 -> {out_dir}")


if __name__ == "__main__":
    main()
