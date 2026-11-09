"""仿真诊断增量：逐次移动反事实 / 空闲车时(headroom) / Oracle 上界。

设计原则（重要）
----------------
1. **不改动调度逻辑**。本模块只消费 ``env.DispatchSimulation`` 在每个时间片
   边界留下的车辆快照，所有分析在仿真结束后离线完成；打开诊断不会改变任何
   一次派单、任何一次 reposition。
2. **合并友好**。``env.py`` 只需要 5 处极小改动（见 ``docs`` 内合并说明）：
   一个 ``--diagnostics`` 开关、两个字段、一个 ``enable_diagnostics()`` 和一个
   快照块。其余全部在本文件，互不干扰。
3. **口径必须标明**。本文件里每个量都区分：
   - ``逐次反事实``：窗口内精确重放（同一请求流、同一车辆状态），但只回放到
     窗口末端，不含窗口外的二阶影响 —— 是"局部精确、全局近似"。
   - ``Oracle``：**宽松上界**，假设被移动的车一到目标区就能吃到一单被拒绝的
     需求，且忽略源区损失。上界都测不出收益，才能下"没有头寸"的结论。

用法
----
单场景::

    python -m src.simulation.diagnostics --config configs/default.yaml \\
        --scenario s002 --request-source real --demand-scale 0.02 \\
        --pred data/processed/simulation/fixture_pred_day_s002.parquet \\
        --seeds 8 --cf-moves 300

批量::

    python -m src.simulation.diagnostics --suite s002,s003 --seeds 8

产出（``--out-dir``）::

    diag_moves_<scenario>_<policy>_s<seed>.parquet   逐次移动反事实
    diag_headroom_<scenario>_<policy>_s<seed>.parquet 每时间片空闲车时
    diag_oracle_<scenario>_<policy>_s<seed>.json      Oracle 上界
    diag_summary.parquet                              所有 (场景, 策略, seed) 汇总
    diag_summary_by_scenario.parquet                  跨 seed 的 mean/std
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ensure_dir, load_config, make_logger, resolve

log = make_logger("diagnostics")


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
@dataclass
class DiagConfig:
    """诊断参数。全部有保守默认值，打开开关即可跑。"""

    idle_radius_min: float = 7.5      # "接得到"的半径：半径内无单 = 有效浪费
    cf_max_moves: int = 300           # 每个 seed 最多做多少次逐次反事实（均匀抽样）
    cf_window_min: float = 30.0       # 单次反事实的回放窗口长度（分钟）
    cf_pad_min: float = 10.0          # 到达后额外观察时长，用于捕捉"到了以后接到单"
    oracle: bool = True
    oracle_max_eta_min: float = 15.0  # Oracle 允许的最长移动时间（与 forecast 一致）
    slot_min: float = 15.0
    seed: int = 20260101


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def travel_matrix(dist_km: np.ndarray, speed_kmh: float) -> np.ndarray:
    """与 ``Geo.travel_min`` 完全一致的行程时间矩阵（分钟，下界 1.0）。"""
    return np.maximum(60.0 * dist_km.astype(np.float64) / max(speed_kmh, 1e-6), 1.0)


def _slot_index(t_min: np.ndarray | float, slot_min: float) -> np.ndarray:
    return np.floor(np.asarray(t_min, dtype=np.float64) / slot_min).astype(np.int64)


# --------------------------------------------------------------------------- #
# 1. 逐次移动的反事实（局部精确重放）
# --------------------------------------------------------------------------- #
def _replay_window(
    win_t: np.ndarray,
    win_z: np.ndarray,
    init_zone: np.ndarray,
    init_free: np.ndarray,
    t0: float,
    t_end: float,
    T: np.ndarray,
    offset: int,
    service_min: float,
    max_wait_min: float,
) -> np.ndarray:
    """在 [t0, t_end) 内重放贪心匹配，返回每条请求是否被服务的布尔数组。

    与 ``GreedyPolicy.assign`` 语义严格一致：
    - 候选为 ``free_at <= now`` 的车辆，按 vid 升序（= 数组下标升序）；
    - 取行程时间最小者，并列时取下标最小者（``np.argmin`` 的第一个）；
    - 最小 ETA > ``max_wait_min`` 则拒绝。

    车辆状态用数组表示，避免 SimPy 事件开销：一次窗口回放是纯 numpy 循环。
    """
    zones = init_zone.copy()
    free = init_free.copy()
    served = np.zeros(len(win_t), dtype=bool)
    if len(win_t) == 0:
        return served

    for i in range(len(win_t)):
        now = float(win_t[i])
        if now < t0 or now >= t_end:
            continue
        idle = np.flatnonzero(free <= now + 1e-9)
        if idle.size == 0:
            continue
        z = int(win_z[i])
        etas = T[zones[idle] - offset, z - offset]
        j = int(np.argmin(etas))
        eta = float(etas[j])
        if eta > max_wait_min:
            continue
        v = int(idle[j])
        served[i] = True
        free[v] = now + eta + service_min
        zones[v] = z
    return served


def _as_min(t, start: pd.Timestamp | None) -> float:
    """把 Timestamp / 数值统一成"自仿真起点起的分钟数"。"""
    if isinstance(t, pd.Timestamp):
        if start is None:
            raise ValueError("move_events 里是 Timestamp，必须传 start")
        return float((t - start).total_seconds() / 60.0)
    return float(t)


def counterfactual_moves(
    snapshots: list[dict],
    move_events: list[dict],
    requests: list[tuple[float, int]],
    T: np.ndarray,
    offset: int,
    service_min: float,
    max_wait_min: float,
    cfg: DiagConfig,
    start: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """对每次 reposition 做"抑制该次移动"的配对回放，得到逐次 Δserved。

    返回列：
    - ``gain_target``：目标区多服务的单数（≥0 才说明这次移动有正向作用）
    - ``loss_source``：源区少服务的单数（≤0）
    - ``delta_served``：窗口内净变化 = 处理臂 − 对照臂
    - ``delta_other``：其他区域的净变化（耦合/挤占效应，通常是负的）

    采样：当移动次数超过 ``cf_max_moves`` 时，均匀抽样并保证首尾各取若干，
    避免只看到某一时段的行为。
    """
    if not move_events or not snapshots:
        return pd.DataFrame()

    snap_by_time = {float(s["time_min"]): s for s in snapshots}
    normalized = []
    for m in move_events:
        mt = _as_min(m["time"], start)
        if mt in snap_by_time:
            normalized.append({**m, "_t": mt})
    moves = normalized
    if not moves:
        return pd.DataFrame()

    if len(moves) > cfg.cf_max_moves:
        rng = np.random.default_rng(cfg.seed)
        idx = np.sort(rng.choice(len(moves), size=cfg.cf_max_moves, replace=False))
        sampled = [moves[i] for i in idx]
        # 额外保留最早/最晚各 5 次，保证覆盖峰值前后
        extra = moves[:5] + moves[-5:]
        seen, moves = set(), []
        for m in extra + sampled:
            key = (m["_t"], m["vehicle_id"])
            if key not in seen:
                seen.add(key)
                moves.append(m)
        moves.sort(key=lambda m: (m["_t"], m["vehicle_id"]))

    # 请求按时间分桶，便于快速取窗口
    req_t = np.array([r[0] for r in requests], dtype=np.float64)
    req_z = np.array([r[1] for r in requests], dtype=np.int64)
    order = np.argsort(req_t, kind="stable")
    req_t, req_z = req_t[order], req_z[order]

    rows: list[dict] = []
    for m in moves:
        t0 = float(m["_t"])
        snap = snap_by_time[t0]
        eta = float(m["eta_min"])
        t_end = t0 + cfg.cf_window_min
        t_start = t0 - 1e-6  # 窗口从移动发生的那一瞬开始

        lo = int(np.searchsorted(req_t, t_start, side="left"))
        hi = int(np.searchsorted(req_t, t_end, side="right"))
        if hi <= lo:
            continue
        win_t, win_z = req_t[lo:hi], req_z[lo:hi]

        base_zone = snap["zone"].copy()
        base_free = snap["free_at"].copy()
        vid = int(m["vehicle_id"])
        src = int(m["from_zone"])
        dst = int(m["to_zone"])

        # 对照臂：车留在源区，状态不变
        ctrl = _replay_window(win_t, win_z, base_zone, base_free, t0, t_end,
                              T, offset, service_min, max_wait_min)

        # 处理臂：车在 t0 出发，t0+eta 才可用
        trt_zone = base_zone.copy()
        trt_free = base_free.copy()
        trt_zone[vid] = dst
        trt_free[vid] = t0 + eta
        trt = _replay_window(win_t, win_z, trt_zone, trt_free, t0, t_end,
                             T, offset, service_min, max_wait_min)

        d = trt.astype(np.int8) - ctrl.astype(np.int8)
        in_tgt = win_z == dst
        in_src = win_z == src
        gain = int(d[in_tgt].sum())
        loss = int(d[in_src].sum())
        other = int(d.sum() - gain - loss)

        rows.append(
            {
                "time": t0,
                "timestamp": (start + pd.Timedelta(minutes=t0)) if start is not None else pd.NaT,
                "vehicle_id": vid,
                "from_zone": src,
                "to_zone": dst,
                "eta_min": eta,
                "requests_in_window": int(len(win_t)),
                "gain_target": gain,
                "loss_source": loss,
                "delta_other": other,
                "delta_served": int(d.sum()),
                "ctrl_served": int(ctrl.sum()),
                "trt_served": int(trt.sum()),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 2. 空闲车时（headroom 曲线）
# --------------------------------------------------------------------------- #
def idle_car_minutes(
    snapshots: list[dict],
    requests: list[tuple[float, int]],
    T: np.ndarray,
    offset: int,
    horizon_min: float,
    cfg: DiagConfig,
    zone_min: int,
    zone_max: int,
    records: pd.DataFrame | None = None,
    start: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """每个时间片统计"空闲车·分钟"与"其中接不到单的部分"。

    口径：
    - 时间片开始时 ``free_at <= t`` 的车计为闲，闲置时长按整片 15 分钟计
      （片内被派走则略微高估，是所有方案里最保守的一侧）；
    - 若该片内没有任何请求落在该车 ``idle_radius_min`` 行程内，则这段闲置
      计入 ``wasted_veh_min`` —— 这正是"调得动但不值得调"的那部分运力。
    - 传入 ``records`` 时额外输出 ``n_rejected`` / ``reject_rate``，
      即该片内被拒单数（``served == 0``），用于和 ``n_idle`` 对照。

    时间基准：``snapshots[*]["time_min"]`` 与 ``requests[*][0]`` 都是相对
    ``start`` 的分钟数；``records`` 用绝对时间，故必须同时传入 ``start``。
    """
    if not snapshots:
        return pd.DataFrame()

    reach = T <= cfg.idle_radius_min           # (n_zone, n_zone) 布尔可达矩阵
    req_t = np.array([r[0] for r in requests], dtype=np.float64)
    req_z = np.array([r[1] for r in requests], dtype=np.int64)
    slot = cfg.slot_min

    # 拒单：按请求发生时间累加，便于 O(log n) 取任意片内的数量
    rej_t = rej_cum = None
    if records is not None and start is not None and len(records):
        rt = (pd.to_datetime(records["request_time"]) - start).dt.total_seconds() / 60.0
        rt = rt.to_numpy(np.float64)
        rej = (records["served"].to_numpy(np.int64) == 0).astype(np.int64)
        order = np.argsort(rt, kind="stable")
        rej_t = rt[order]
        rej_cum = np.concatenate([[0], np.cumsum(rej[order])])

    rows: list[dict] = []
    for s in snapshots:
        t = float(s["time_min"])
        t1 = min(t + slot, horizon_min)
        dur = max(t1 - t, 0.0)
        if dur <= 0:
            continue
        idle_mask = s["free_at"] <= t + 1e-9
        idle_z = s["zone"][idle_mask]
        n_idle = int(idle_mask.sum())

        lo = int(np.searchsorted(req_t, t, side="left"))
        hi = int(np.searchsorted(req_t, t1, side="left"))
        zs = np.unique(req_z[lo:hi]) if hi > lo else np.array([], dtype=np.int64)

        row = {"time": t, "n_idle": n_idle, "n_requests": int(hi - lo)}
        if rej_t is not None:
            a = int(np.searchsorted(rej_t, t, side="left"))
            b = int(np.searchsorted(rej_t, t1, side="left"))
            n_rej = int(rej_cum[b] - rej_cum[a])
            row["n_rejected"] = n_rej
            row["reject_rate"] = float(n_rej / max(int(hi - lo), 1))

        if n_idle == 0:
            row.update({"idle_veh_min": 0.0, "wasted_veh_min": 0.0})
            rows.append(row)
            continue

        if zs.size == 0:
            wasted_n = n_idle
        else:
            # 每辆闲车是否至少有一个请求落在其可达半径内
            cover = reach[idle_z - offset][:, zs - offset].any(axis=1)
            wasted_n = int((~cover).sum())

        row.update(
            {
                "idle_veh_min": float(n_idle * dur),
                "wasted_veh_min": float(wasted_n * dur),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 2.5 覆盖空洞（"空间互斥"的那一半证据）
# --------------------------------------------------------------------------- #
def coverage_holes(
    snapshots: list[dict],
    demand: pd.DataFrame,
    T: np.ndarray,
    offset: int,
    max_wait_min: float,
    slot_min: float = 15.0,
) -> pd.DataFrame:
    """逐片找出"有需求、但派单半径内一辆空闲车都没有"的区。

    判定与 ``GreedyPolicy.assign`` 完全一致：只要有一辆空闲车的行程时间
    ``<= max_wait_min``，该区就不算空洞（因为请求仍然能被接走）。

    对每个空洞再算 **最近空闲车的行程时间** ``eta_nearest`` —— 这才是
    "补这个洞要多久"的真实成本，也是判断预调度可不可行的唯一依据。

    返回列：``time`` / ``zone`` / ``demand`` / ``eta_nearest`` / ``n_idle``。
    单次调用只处理"该片存在空闲车"的情形；整片没有空闲车时 ``eta_nearest``
    为 ``inf``（物理上无车可调）。
    """
    if not snapshots or len(demand) == 0:
        return pd.DataFrame()

    rows: list[dict] = []
    n_slots = len(demand)
    for s in snapshots:
        t = float(s["time_min"])
        k = int(round(t / slot_min))
        if k >= n_slots:
            k = n_slots - 1
        row = demand.iloc[k].to_numpy(np.float64)
        dz = np.flatnonzero(row > 0.0)
        if dz.size == 0:
            continue
        idle_mask = s["free_at"] <= t + 1e-9
        idle_z = s["zone"][idle_mask]
        n_idle = int(idle_mask.sum())
        if n_idle == 0:
            for j in dz:
                rows.append({"time": t, "zone": int(j + offset),
                             "demand": float(row[j]),
                             "eta_nearest": float("inf"), "n_idle": 0})
            continue

        M = T[np.ix_(idle_z - offset, dz - offset)]      # (n_idle, n_demand_zone)
        covered = (M <= max_wait_min).any(axis=0)
        if covered.all():
            continue
        nearest = M.min(axis=0)
        for j, cov, eta in zip(dz[~covered], covered[~covered], nearest[~covered]):
            rows.append({"time": t, "zone": int(j + offset),
                         "demand": float(row[j]),
                         "eta_nearest": float(eta), "n_idle": n_idle})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 3. Oracle 上界
# --------------------------------------------------------------------------- #
def _edge_weight(eta: float, slot_min: float, service_min: float) -> float:
    """一条边（一次移动）在当前时间片内最多能换来多少单，0~1。"""
    return float(np.clip((slot_min - eta) / max(service_min, 1e-6), 0.0, 1.0))


def _transport_greedy(supply: np.ndarray, unmet: np.ndarray, T: np.ndarray,
                      offset: int, max_eta: float, slot_min: float,
                      service_min: float) -> tuple[float, float]:
    """等收益运输问题的贪心解（最小费用最大流在等收益下的等价解）。

    所有目标区的单位收益都等于"多服务一单"，最小费用最大流退化为"按行程时间
    从近到远分配"。返回 (移车数, 折算单数)，后者按到达后剩余时间打折。
    """
    src_idx = np.flatnonzero(supply > 0)
    tgt_idx = np.flatnonzero(unmet > 0)
    if src_idx.size == 0 or tgt_idx.size == 0:
        return 0.0, 0.0
    sup = supply.astype(np.float64).copy()
    dem = unmet.astype(np.float64).copy()

    edges = []
    for i in src_idx:
        for j in tgt_idx:
            if i == j:
                continue
            eta = float(T[i, j])
            if eta > max_eta:
                continue
            if _edge_weight(eta, slot_min, service_min) <= 0:
                continue
            edges.append((eta, int(i), int(j)))
    edges.sort(key=lambda e: (e[0], e[1], e[2]))

    cars = 0.0
    earned = 0.0
    for eta, i, j in edges:
        x = min(sup[i], dem[j])
        if x <= 1e-9:
            continue
        sup[i] -= x
        dem[j] -= x
        cars += x
        earned += x * _edge_weight(eta, slot_min, service_min)
    return float(cars), float(earned)


def _transport_flow(supply: np.ndarray, unmet: np.ndarray, T: np.ndarray,
                    offset: int, max_eta: float, slot_min: float,
                    service_min: float) -> tuple[float, float] | None:
    """min-cost max-flow 版本（networkx），失败返回 None 由调用方回退贪心。

    建图：S → 源区（容量=空闲车数）→ 目标区（容量=空闲车数，权=ETA）
    → T（容量=该片被拒绝单数）。等收益下最大流即最大可补单数，最小费用
    负责在同等补单量下选总行程最短的分配。
    """
    try:
        import networkx as nx
    except Exception:                                    # pragma: no cover
        return None
    src_idx = np.flatnonzero(supply > 0)
    tgt_idx = np.flatnonzero(unmet > 0)
    if src_idx.size == 0 or tgt_idx.size == 0:
        return 0.0, 0.0

    G = nx.DiGraph()
    for i in src_idx:
        G.add_edge("S", f"a{i}", capacity=int(np.floor(supply[i])), weight=0)
    for j in tgt_idx:
        G.add_edge(f"b{j}", "T", capacity=int(np.ceil(unmet[j])), weight=0)
    for i in src_idx:
        for j in tgt_idx:
            eta = float(T[i, j])
            if i == j or eta > max_eta:
                continue
            G.add_edge(f"a{i}", f"b{j}", capacity=int(np.floor(supply[i])),
                       weight=int(round(eta)))
    try:
        flow = nx.max_flow_min_cost(G, "S", "T")
    except Exception:                                    # pragma: no cover
        return None

    cars = 0.0
    earned = 0.0
    for i in src_idx:
        for j, val in flow.get(f"a{i}", {}).items():
            if not str(j).startswith("b") or val <= 0:
                continue
            jj = int(str(j)[1:])
            cars += float(val)
            earned += float(val) * _edge_weight(float(T[i, jj]), slot_min, service_min)
    return float(cars), float(earned)


def oracle_upper_bound(
    snapshots: list[dict],
    records: pd.DataFrame,
    T: np.ndarray,
    offset: int,
    cfg: DiagConfig,
    start: pd.Timestamp,
    total_requests: int,
    service_min: float,
    zone_min: int,
    zone_max: int,
) -> dict:
    """完美信息下的调度收益**上界**。

    对每个时间片：
    - 供给 = 该片开始时各区空闲车数（真实状态）；
    - 需求 = 该片内**被拒绝**的请求数（真实记录）—— 完美信息才知道哪些单会流失；
    - 允许把车移到任一 ETA ≤ ``oracle_max_eta_min`` 的区，收益按到达后本片
      剩余时间折算（最多 1 单）。
    这是极宽松的上界：忽略源区损失、忽略"这单可能本来就有人接"、允许全知。
    若它都接近 0，就可以判定"没有头寸"。
    """
    if not snapshots or records.empty:
        return {}

    n = zone_max - zone_min + 1
    slot = cfg.slot_min
    rej = records[records["served"] == 0]
    rej_slot = _slot_index((pd.to_datetime(rej["request_time"]) - start).dt.total_seconds() / 60.0, slot)
    unmet_by_slot: dict[int, np.ndarray] = {}
    for k, grp in rej.assign(_s=rej_slot).groupby("_s"):
        v = np.zeros(n)
        np.add.at(v, grp["zone_id"].to_numpy(np.int64) - zone_min, 1.0)
        unmet_by_slot[int(k)] = v

    served_total = float((records["served"] == 1).sum())
    # 该片到达的全部请求（含已服务），用来估计源区"自用需求"
    all_slot = _slot_index(
        (pd.to_datetime(records["request_time"]) - start).dt.total_seconds() / 60.0, slot)
    req_by_slot: dict[int, np.ndarray] = {}
    for k, grp in records.assign(_s=all_slot).groupby("_s"):
        v = np.zeros(n)
        np.add.at(v, grp["zone_id"].to_numpy(np.int64) - zone_min, 1.0)
        req_by_slot[int(k)] = v

    def _solve(mode: str) -> tuple[float, float, int, float]:
        """mode='loose'：全部空闲车 / 不折价；mode='tight'：只动余量 / 折价。"""
        cars_tot = earned_tot = 0.0
        slots = 0
        eff: list[float] = []
        for s in snapshots:
            t = float(s["time_min"])
            k = int(np.floor(t / slot))
            unmet = unmet_by_slot.get(k)
            if unmet is None or unmet.sum() <= 0:
                continue
            idle_mask = s["free_at"] <= t + 1e-9
            supply = np.zeros(n)
            np.add.at(supply, s["zone"][idle_mask].astype(np.int64) - zone_min, 1.0)
            if mode == "tight":
                # 源区先自用：一个时间片内一辆车顶多接一单，多出来的才算余量
                req = req_by_slot.get(k)
                if req is not None:
                    supply = np.maximum(0.0, supply - req)
            if supply.sum() <= 0:
                continue

            got = _transport_flow(supply, unmet, T, offset, cfg.oracle_max_eta_min, slot, service_min)
            if got is None:
                got = _transport_greedy(supply, unmet, T, offset,
                                        cfg.oracle_max_eta_min, slot, service_min)
            cars, earned = got
            cap = min(float(unmet.sum()), float(supply.sum()))
            cars = min(float(cars), cap)
            earned = min(float(earned), cars)
            cars_tot += cars
            earned_tot += (cars if mode == "loose" else earned)
            slots += 1
            eff.append(cars / max(cap, 1e-9))
        return cars_tot, earned_tot, slots, float(np.mean(eff)) if eff else 0.0

    cars_loose, served_loose, _, _ = _solve("loose")
    cars_tight, served_tight, slots_tight, eff_tight = _solve("tight")

    return {
        "oracle_moves_ub_loose": round(cars_loose, 1),
        "oracle_delta_pp_ub_loose": round(100.0 * served_loose / max(total_requests, 1), 4),
        "oracle_moves_ub": round(cars_tight, 1),
        "oracle_delta_pp_ub": round(100.0 * served_tight / max(total_requests, 1), 4),
        "oracle_slots_considered": slots_tight,
        "oracle_capacity_utilisation": round(eff_tight, 4),
        "served_greedy": served_total,
        "total_requests": int(total_requests),
    }


# --------------------------------------------------------------------------- #
# 4. env.py 入口（--diagnostics 时调用）
# --------------------------------------------------------------------------- #
def report_from_sims(
    sims: list,
    records: list[pd.DataFrame],
    policies: list[str],
    requests: list[tuple[float, int]],
    geo,
    cfg: dict,
    start: pd.Timestamp,
    horizon_min: float,
    zone_min: int,
    zone_max: int,
    out_dir: str | Path,
    diag_kwargs: dict | None = None,
) -> pd.DataFrame:
    """在 env.main 跑完两臂后调用：产出逐次反事实/空闲车时/oracle，并打印摘要。

    只读取 ``sim`` 上的只读快照与事件，不会重跑仿真、不会改变任何结果文件。
    """
    kw = {k: v for k, v in (diag_kwargs or {}).items() if k in DiagConfig.__dataclass_fields__}
    diag = DiagConfig(**kw)
    out_dir = Path(out_dir)
    ensure_dir(out_dir)

    rows: list[dict] = []
    for name, sim, rec in zip(policies, sims, records):
        cf, hr, orc = analyze_run(sim, rec, requests, geo, cfg, diag, start,
                                  horizon_min, zone_min, zone_max)
        n_moves = len(getattr(sim, "reposition_events", []))
        sr = float((rec["served"] == 1).mean()) if len(rec) else 0.0
        row = summarize(cf, hr, orc, n_moves, len(rec), sr)
        row["policy"] = name
        rows.append(row)

        if len(cf):
            cf.to_parquet(out_dir / f"diag_moves_{name}.parquet", compression="zstd", index=False)
        if len(hr):
            hr.to_parquet(out_dir / f"diag_headroom_{name}.parquet", compression="zstd", index=False)
        if orc:
            (out_dir / f"diag_oracle_{name}.json").write_text(
                json.dumps(orc, ensure_ascii=False, indent=2), encoding="utf-8")

    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_parquet(out_dir / "diag_summary.parquet", compression="zstd", index=False)
        cols = [c for c in ["policy", "served_rate", "moves_total", "cf_sampled",
                            "cf_positive_share", "cf_mean_delta", "cf_se_delta",
                            "cf_extrapolated_delta", "idle_car_hours", "wasted_car_hours",
                            "wasted_share", "oracle_delta_pp_ub_loose", "oracle_delta_pp_ub"]
                if c in df.columns]
        print("\n== 诊断摘要 ==")
        print(df[cols].round(4).to_string(index=False))
        print(f"\n诊断产出 -> {out_dir}")
    return df


# --------------------------------------------------------------------------- #
# 5. 单次运行的事后分析
# --------------------------------------------------------------------------- #
def analyze_run(
    sim,
    records: pd.DataFrame,
    requests: list[tuple[float, int]],
    geo,
    cfg_sim: dict,
    diag: DiagConfig,
    start: pd.Timestamp,
    horizon_min: float,
    zone_min: int,
    zone_max: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """对一次已完成的仿真做全部离线诊断。返回 (moves_df, headroom_df, oracle)。"""
    T = travel_matrix(geo.dist_km, float(cfg_sim.get("speed_kmh", 25)))
    offset = int(geo.zones[0])
    max_wait = float(cfg_sim.get("max_wait_min", 30.0))
    service = float(cfg_sim.get("service_time_min", 12.0))

    snapshots = getattr(sim, "diag_snapshots", [])
    moves = getattr(sim, "reposition_events", [])

    cf = counterfactual_moves(snapshots, moves, requests, T, offset,
                              service, max_wait, diag, start=start)
    hr = idle_car_minutes(snapshots, requests, T, offset, horizon_min, diag,
                          zone_min, zone_max, records=records, start=start)
    orc = {}
    if diag.oracle:
        orc = oracle_upper_bound(snapshots, records, T, offset, diag, start,
                                 len(records), service, zone_min, zone_max)
    return cf, hr, orc


def summarize(cf: pd.DataFrame, hr: pd.DataFrame, orc: dict,
              n_moves_total: int, total_requests: int, served_rate: float) -> dict:
    """把三块结果压成一行可比的指标。"""
    out = {
        "total_requests": int(total_requests),
        "served_rate": round(float(served_rate), 6),
        "moves_total": int(n_moves_total),
        "cf_sampled": int(len(cf)),
    }
    if len(cf):
        d = cf["delta_served"].to_numpy(np.float64)
        out.update(
            {
                "cf_positive_share": round(float((d > 0).mean()), 4),
                "cf_negative_share": round(float((d < 0).mean()), 4),
                "cf_mean_delta": round(float(d.mean()), 4),
                "cf_se_delta": round(float(d.std(ddof=1) / np.sqrt(len(d))), 4) if len(d) > 1 else float("nan"),
                "cf_sum_gain_target": int(cf["gain_target"].sum()),
                "cf_sum_loss_source": int(cf["loss_source"].sum()),
                "cf_extrapolated_delta": round(float(d.mean() * n_moves_total), 1),
            }
        )
    if len(hr):
        idle = float(hr["idle_veh_min"].sum())
        wasted = float(hr["wasted_veh_min"].sum())
        out.update(
            {
                "idle_car_hours": round(idle / 60.0, 1),
                "wasted_car_hours": round(wasted / 60.0, 1),
                "wasted_share": round(wasted / idle, 4) if idle > 0 else float("nan"),
            }
        )
    out.update(orc)
    return out


# --------------------------------------------------------------------------- #
# 6. 数据装载（独立于 env.py，便于在队友改动落地前先跑）
# --------------------------------------------------------------------------- #
def load_wide(path: str | Path, value_col: str, start: pd.Timestamp,
              end: pd.Timestamp, zone_min: int, zone_max: int,
              scale: float = 1.0) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=["timestamp", "zone_id", value_col])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[(df["timestamp"] >= start) & (df["timestamp"] < end)]
    if df.empty:
        raise ValueError(f"{path} 在 [{start}, {end}) 内没有数据")
    zones = np.arange(zone_min, zone_max + 1)
    wide = (
        df.pivot_table(index="timestamp", columns="zone_id", values=value_col, aggfunc="sum")
        .reindex(columns=zones).fillna(0.0).sort_index()
    )
    return (wide * float(scale)).clip(lower=0)


def _build_requests(demand: pd.DataFrame, seed: int) -> list[tuple[float, int]]:
    """与 ``env.generate_requests`` 逐位一致的泊松生成（此处复制以保持独立）。"""
    times = demand.index
    step_min = float((times[1] - times[0]).total_seconds() / 60.0) if len(times) > 1 else 15.0
    t0 = times[0]
    rng = np.random.default_rng(seed)
    out: list[tuple[float, int]] = []
    for ts, row in demand.iterrows():
        off = (ts - t0).total_seconds() / 60.0
        for zone, mu in row.items():
            mu = float(mu)
            if mu <= 0:
                continue
            for _ in range(rng.poisson(mu)):
                out.append((off + rng.uniform(0, step_min), int(zone)))
    out.sort(key=lambda x: x[0])
    return out


def run_one(
    cfg_all: dict,
    request_demand: pd.DataFrame,
    signal_demand: pd.DataFrame,
    start: pd.Timestamp,
    horizon: float,
    policy_names: list[str],
    diag: DiagConfig,
    zone_min: int,
    zone_max: int,
    seed: int,
) -> dict[str, dict]:
    """跑一遍所有策略并做诊断。两臂共享请求流与初始车队（配对比较）。"""
    from src.simulation.env import DispatchSimulation, load_geo
    from src.simulation.policy import make_policy

    cfg = dict(cfg_all.get("simulation", {}))
    cfg["seed"] = int(seed)
    geo = load_geo(cfg_all["paths"]["zone_centroids"], zone_min, zone_max)
    requests = _build_requests(request_demand, int(seed))

    rng = np.random.default_rng(int(seed))
    first = request_demand.iloc[: min(4, len(request_demand))].sum(axis=0).to_numpy(np.float64)
    w = first / first.sum() if first.sum() > 0 else np.full(len(first), 1 / len(first))
    initial = rng.choice(geo.zones, size=int(cfg.get("n_vehicles", 200)), p=w)

    results: dict[str, dict] = {}
    for name in policy_names:
        policy = make_policy(name, **cfg)
        sim = DispatchSimulation(requests, initial, geo, policy, cfg, start, horizon)
        sim.enable_diagnostics()
        rec, summ = sim.run(signal_demand.index, signal_demand)
        cf, hr, orc = analyze_run(sim, rec, requests, geo, cfg, diag, start,
                                  horizon, zone_min, zone_max)
        results[name] = {
            "moves": cf.assign(policy=name, seed=int(seed)),
            "headroom": hr.assign(policy=name, seed=int(seed)),
            "oracle": orc,
            "summary": summ,
            "n_moves": int(len(getattr(sim, "reposition_events", []))),
        }
    return results


# --------------------------------------------------------------------------- #
# 7. CLI：批量跑 s002 / s003 × N seeds
# --------------------------------------------------------------------------- #
def _scale_from_name(name: str) -> float:
    """s002 -> 0.02；解析失败返回 1.0。"""
    try:
        return int(name.lstrip("sS")) / 100.0
    except Exception:
        return 1.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Simulation diagnostics: CF moves / headroom / oracle.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--scenario", default=None, help="单场景，如 s002")
    p.add_argument("--suite", default=None, help="逗号分隔，如 s002,s003")
    p.add_argument("--pred-dir", default="data/processed/simulation")
    p.add_argument("--pred", default=None)
    p.add_argument("--request-source", default="real", choices=["real", "pred"],
                   help="订单流来源；real = 真实面板（等价于 env 的 --demand-from）")
    p.add_argument("--real-panel", default="data/processed/sample_day.parquet")
    p.add_argument("--real-col", default="demand")
    p.add_argument("--demand-scale", type=float, default=None,
                   help="真实面板抽稀比例；缺省从场景名解析（s002 -> 0.02）")
    p.add_argument("--signal-scale", type=float, default=1.0,
                   help="策略信号的缩放。fixture 已按 scale 生成填 1.0；"
                        "原始预测文件要与 demand-scale 一致（如 0.02），否则缺口被放大")
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--seed0", type=int, default=42)
    p.add_argument("--policies", default="greedy,forecast")
    p.add_argument("--cf-moves", type=int, default=300)
    p.add_argument("--idle-radius", type=float, default=7.5)
    p.add_argument("--cf-window", type=float, default=30.0)
    p.add_argument("--no-oracle", action="store_true")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--out-dir", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg_all = load_config(args.config)
    sim_cfg = cfg_all.get("simulation", {})
    start = pd.Timestamp(args.start or sim_cfg["start"])
    end = pd.Timestamp(args.end or sim_cfg["end"])
    horizon = (end - start).total_seconds() / 60.0
    if horizon <= 0:
        raise ValueError("结束时间必须晚于开始时间")

    zone_min = int(cfg_all["data"].get("zone_min", 1))
    zone_max = int(cfg_all["data"].get("zone_max", 263))
    names = [s.strip() for s in (args.suite or args.scenario or "s002").split(",") if s.strip()]
    policies = [s.strip() for s in args.policies.split(",") if s.strip()]

    out_dir = Path(args.out_dir) if args.out_dir else resolve(cfg_all["paths"]["simulation_dir"]) / "diagnostics"
    ensure_dir(out_dir)

    diag = DiagConfig(
        idle_radius_min=float(args.idle_radius),
        cf_max_moves=int(args.cf_moves),
        cf_window_min=float(args.cf_window),
        oracle=not args.no_oracle,
        seed=int(args.seed0),
    )

    all_summary: list[dict] = []
    all_moves: list[pd.DataFrame] = []
    all_headroom: list[pd.DataFrame] = []

    for name in names:
        pred_path = Path(args.pred) if args.pred else resolve(args.pred_dir) / f"fixture_pred_day_{name}.parquet"
        if not pred_path.exists():
            raise FileNotFoundError(f"缺少预测 fixture: {pred_path}（先跑 make_fixture）")
        signal = load_wide(pred_path, "predicted_demand", start, end, zone_min, zone_max,
                           scale=float(args.signal_scale))

        scale = args.demand_scale if args.demand_scale is not None else _scale_from_name(name)
        if args.request_source == "real":
            req_df = load_wide(resolve(args.real_panel), args.real_col, start, end,
                               zone_min, zone_max, scale=scale)
        else:
            req_df = signal.copy()          # 旧口径：预测即事实（仅用于对照，别用它下结论）

        log.info("[%s] 订单流=%s(scale=%g) 信号=%s | %d 片",
                 name, args.request_source, scale, pred_path.name, len(signal))

        for i in range(int(args.seeds)):
            seed = int(args.seed0) + i
            res = run_one(cfg_all, req_df, signal, start, horizon, policies,
                          diag, zone_min, zone_max, seed)
            for pol in policies:
                r = res[pol]
                summ = r["summary"]
                row = summarize(r["moves"], r["headroom"], r["oracle"],
                                int(r["n_moves"]),
                                int(summ.get("total_requests", 0)),
                                float(summ.get("served_rate", 0.0)))
                row.update({"scenario": name, "policy": pol, "seed": seed,
                            "demand_scale": scale})
                all_summary.append(row)
                if len(r["moves"]):
                    all_moves.append(r["moves"].assign(scenario=name, demand_scale=scale))
                if len(r["headroom"]):
                    all_headroom.append(r["headroom"].assign(scenario=name, demand_scale=scale))
                log.info("  %s seed=%d %-8s 服务率 %.4f | 移动 %d(采样 %d) | 正边际占比 %.3f "
                         "| 外推Δ %+.1f 单 | 空驶浪费 %.3f | OracleΔpp(松) %+.3f",
                         name, seed, pol, row["served_rate"], row["moves_total"],
                         row["cf_sampled"], row.get("cf_positive_share", float("nan")),
                         row.get("cf_extrapolated_delta", float("nan")),
                         row.get("wasted_share", float("nan")),
                         row.get("oracle_delta_pp_ub_loose", float("nan")))

    sdf = pd.DataFrame(all_summary)
    sdf.to_parquet(out_dir / "diag_summary.parquet", compression="zstd", index=False)
    if all_headroom:
        pd.concat(all_headroom, ignore_index=True).to_parquet(
            out_dir / "diag_headroom_all.parquet", compression="zstd", index=False)
    if all_moves:
        pd.concat(all_moves, ignore_index=True).to_parquet(
            out_dir / "diag_moves_all.parquet", compression="zstd", index=False)

    num = [c for c in sdf.columns if sdf[c].dtype.kind in "if"]
    agg = sdf.groupby(["scenario", "demand_scale", "policy"], observed=True)[num].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg.to_parquet(out_dir / "diag_summary_by_scenario.parquet", compression="zstd", index=False)

    show = ["scenario", "policy", "served_rate_mean", "moves_total_mean",
            "cf_positive_share_mean", "cf_mean_delta_mean", "cf_extrapolated_delta_mean",
            "idle_car_hours_mean", "wasted_car_hours_mean", "wasted_share_mean",
            "oracle_delta_pp_ub_loose_mean", "oracle_delta_pp_ub_mean"]
    show = [c for c in show if c in agg.columns]
    print("\n== 跨 seed 汇总（mean）==")
    print(agg[show].round(4).to_string(index=False))
    print("\n列含义: cf_positive_share=边际为正的移动占比 | cf_extrapolated_delta=按采样均值外推全天的Δ单数")
    print("        oracle_delta_pp_ub_loose 是极宽松上界（每挪一车换一单，忽略源区损失）")
    print("\n已写出:", out_dir)


if __name__ == "__main__":
    main()
