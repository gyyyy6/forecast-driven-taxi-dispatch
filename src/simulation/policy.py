"""调度策略：最近车辆贪心 vs 基于预测的预调度。

策略只依赖:
    - 当前空闲车辆及其区域
    - 请求区域
    - 区域间行程时间矩阵
    - （仅 forecast）下一时间片的预测需求

设计要点（v2）:
    1. 缺口量纲一致：需求是"单/15min"，必须折算成"需要多少辆车"
       （单车 15 分钟最多完成 15 / (service_time + 平均接驾) 单）；
    2. 取车不再要求"本地有富余"——稀缺工况下该集合恒为空，
       改为只从"比目标区更不缺车"的区域抽车（比较需求/供给比）；
    3. 比例与阈值全部由 YAML 注入，便于场景实验。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

import numpy as np

TravelTimeFn = Callable[[int, int], float]


@dataclass
class Vehicle:
    vid: int
    zone: int
    free_at: float = 0.0
    trips: int = 0
    deadhead_km: float = 0.0


class DispatchPolicy(ABC):
    name: str = "base"
    # 是否需要 env 注册 reposition 循环（纯匹配策略为 False）
    does_reposition: bool = False

    def __init__(self, max_wait_min: float = 30.0):
        self.max_wait_min = max_wait_min

    @abstractmethod
    def assign(
        self, request_zone: int, now: float, idle: list[Vehicle], travel_min: TravelTimeFn
    ) -> tuple[Vehicle | None, float]:
        """返回 (车辆, ETA 分钟)；无可用车辆返回 (None, inf)。"""

    def reposition(
        self,
        now: float,
        idle: list[Vehicle],
        next_demand: dict[int, float],
        travel_min: TravelTimeFn,
        travel_km: Callable[[int, int], float],
    ) -> list[tuple[Vehicle, int, float]]:
        """返回 [(车辆, 目标区域, 行程时间)]。默认不调度。"""
        return []


class GreedyPolicy(DispatchPolicy):
    """最近空闲车辆 + 等待上限拒绝。"""

    name = "greedy"

    def assign(self, request_zone, now, idle, travel_min):
        if not idle:
            return None, float("inf")
        etas = np.array([travel_min(v.zone, request_zone) for v in idle], dtype=np.float64)
        i = int(np.argmin(etas))
        if etas[i] > self.max_wait_min:
            return None, float("inf")
        return idle[i], float(etas[i])


class ForecastPolicy(GreedyPolicy):
    """贪心匹配 + 基于下一时间片预测的预调度。

    预调度只在"目标区需求折算成车辆数后仍缺车"时触发，
    并且只从需求/供给比更低的区域抽车，避免把稀缺资源从更缺的地方挪走。
    """

    name = "forecast"
    does_reposition = True

    def __init__(
        self,
        max_wait_min: float = 30.0,
        service_time_min: float = 12.0,
        max_move_ratio: float = 0.25,
        min_demand_gain: float = 0.3,
        lookahead_steps: int = 1,
        mean_pickup_min: float = 5.0,
    ):
        super().__init__(max_wait_min=max_wait_min)
        self.service_time_min = float(service_time_min)
        self.max_move_ratio = float(max_move_ratio)
        self.min_demand_gain = float(min_demand_gain)
        self.lookahead_steps = int(lookahead_steps)
        self.mean_pickup_min = float(mean_pickup_min)

    # ---- 内部工具 ----
    @property
    def cycle_min(self) -> float:
        """单车完成一单所需时间（服务 + 平均接驾）。"""
        return self.service_time_min + self.mean_pickup_min

    def _needed_vehicles(
        self, demand_by_zone: dict[int, float], zones
    ) -> dict[int, float]:
        """把"单 / 15 分钟 / 区"折算成"需要的车辆数"。"""
        factor = self.cycle_min / 15.0
        return {z: float(demand_by_zone.get(z, 0.0)) * factor for z in zones}

    # ---- 预调度 ----
    def reposition(self, now, idle, next_demand, travel_min, travel_km):
        if not idle or not next_demand:
            return []

        idle_by_zone: dict[int, list[Vehicle]] = {}
        for v in idle:
            idle_by_zone.setdefault(v.zone, []).append(v)

        supply = {z: len(vs) for z, vs in idle_by_zone.items()}
        zones = {int(z) for z in next_demand} | set(supply)
        need = self._needed_vehicles(next_demand, zones)

        # 只对正缺口区域预调度
        deficit = {
            z: need[z] - supply.get(z, 0)
            for z in zones
            if need[z] - supply.get(z, 0) >= self.min_demand_gain
        }
        if not deficit:
            return []

        max_moves = max(1, int(len(idle) * self.max_move_ratio))
        targets = sorted(deficit, key=deficit.get, reverse=True)
        max_eta = min(self.max_wait_min, 15.0)

        moved: set[int] = set()
        moves: list[tuple[Vehicle, int, float]] = []

        for target in targets:
            if len(moves) >= max_moves:
                break

            # 目标区"每辆车要扛多少单"，越小说明越不缺车
            tgt_util = need[target] / max(supply.get(target, 0) + 1, 1)

            candidates: list[tuple[float, Vehicle]] = []
            for z, vs in idle_by_zone.items():
                if z == target:
                    continue
                src_util = need.get(z, 0.0) / max(supply.get(z, 0), 1)
                if src_util >= tgt_util:
                    continue                      # 不从更缺车的区域抽车
                for v in vs:
                    if v.vid in moved:
                        continue
                    candidates.append((travel_min(z, target), v))

            if not candidates:
                continue

            candidates.sort(key=lambda x: x[0])
            eta, vehicle = candidates[0]
            if eta > max_eta:
                continue                          # 预调度必须在一个时间片内到位

            moves.append((vehicle, target, eta))
            moved.add(vehicle.vid)
            supply[vehicle.zone] = supply.get(vehicle.zone, 1) - 1
            supply[target] = supply.get(target, 0) + 1

        return moves


class MarginalPolicy(GreedyPolicy):
    """按"绝对边际（预期单数）"决策的极简预调度器。

    与 ``ForecastPolicy`` 的本质差别：后者用**相对量**（需求/供给比）判断缺口，
    负荷一高就自动把配额用满，于是移动次数随负荷单调上升；本策略只看
    **这次移动能净增多少单**，净值低于阈值就不动，因此移动次数由"机会"决定，
    而不是由"配额"决定。

    单次移动的净收益（单位：单 / 窗口）：

        gain(t, eta) = m(D_t, n_t) * clip((W - eta) / W, 0, 1)
        loss(s)      = m(D_s, n_s - 1)
        net          = gain - loss

    其中 ``m(D, n) = min(D, n + 1) - min(D, n)`` 是"再加一辆空闲车能多接几单"
    （0 或 1），``D`` 为窗口内需求，``n`` 为当前空闲车数。``net >= min_net_gain``
    才移动 —— 阈值是"单"，不是"比例"，这就是所谓绝对边际。

    另外两条现实约束：
    - ``max_moves_per_step``：每 15 分钟最多动几辆（默认 2）；
    - ``cooldown_min``：同一辆车两次移动的最小间隔，抑制来回拉扯。

    ``gain_mode`` 决定"缺口"怎么算，这是本策略最关键的一处：

    - ``queue``（默认）：``m(D, n) = min(D, n+1) - min(D, n)``，即"再加一辆
      空闲车，该区能多接几单"。问题在于它假设匹配是**区内**的，而
      ``GreedyPolicy.assign`` 实际是 30 分钟半径内最近的空闲车 —— 只要半径内
      任意位置有车，该区就不缺车，于是这个 gain 系统性高估。
    - ``hole``：只有当目标区在 ``max_wait_min`` 半径内**一辆空闲车都没有**时
      才认为有收益（覆盖空洞）。这与"把目标集合从需求缺口改成违约风险"是同
      一件事，也是诊断结论给出的充要条件之一。
    """

    name = "marginal"
    does_reposition = True

    def __init__(
        self,
        max_wait_min: float = 30.0,
        service_time_min: float = 12.0,
        mean_pickup_min: float = 5.0,
        window_min: float = 15.0,
        lookahead_steps: int = 1,
        min_net_gain: float = 0.5,
        max_moves_per_step: int = 2,
        max_eta_min: float = 15.0,
        cooldown_min: float = 45.0,
        top_targets: int = 20,
        gain_mode: str = "queue",
    ):
        super().__init__(max_wait_min=max_wait_min)
        self.service_time_min = float(service_time_min)
        self.mean_pickup_min = float(mean_pickup_min)
        self.window_min = float(window_min)
        self.lookahead_steps = int(lookahead_steps)
        self.min_net_gain = float(min_net_gain)
        self.max_moves_per_step = int(max_moves_per_step)
        self.max_eta_min = float(max_eta_min)
        self.cooldown_min = float(cooldown_min)
        self.top_targets = int(top_targets)
        if gain_mode not in ("queue", "hole"):
            raise ValueError(f"gain_mode 只支持 queue / hole，收到 {gain_mode}")
        self.gain_mode = gain_mode

        self._eta_cache: dict[tuple[int, int], float] = {}
        self._last_move_at: dict[int, float] = {}
        # 观测计数（不影响决策）
        self.n_moves = 0
        self.n_considered_steps = 0

    @property
    def cycle_min(self) -> float:
        return self.service_time_min + self.mean_pickup_min

    # ---- 工具 ----
    def _eta(self, travel_min: TravelTimeFn, a: int, b: int) -> float:
        key = (a, b)
        v = self._eta_cache.get(key)
        if v is None:
            v = float(travel_min(a, b))
            self._eta_cache[key] = v
        return v

    def _marginal(self, D: float, n: float) -> float:
        """再加一辆空闲车，该区能多接几单（0~1）。"""
        return float(min(D, n + 1.0) - min(D, n))

    # ---- 预调度 ----
    def _hole_gain(self, D: dict[int, float], n: dict[int, float],
                   travel_min: TravelTimeFn) -> dict[int, float]:
        """覆盖空洞口径：该区 30 分钟半径内没有任何空闲车 → gain = 1。"""
        srcs = [z for z in D if n.get(z, 0.0) > 0.0]
        tgts = [z for z in D if D[z] > 0.0]
        if not srcs or not tgts:
            return {z: 0.0 for z in D}
        E = np.empty((len(srcs), len(tgts)), dtype=np.float64)
        for i, a in enumerate(srcs):
            for j, b in enumerate(tgts):
                E[i, j] = self._eta(travel_min, a, b)
        covered = (E <= self.max_wait_min).any(axis=0)
        out = {z: 0.0 for z in D}
        for z, cov in zip(tgts, covered):
            out[z] = 0.0 if cov else 1.0
        return out

    def reposition(self, now, idle, next_demand, travel_min, travel_km):
        if not idle or not next_demand:
            return []
        self.n_considered_steps += 1

        W = self.window_min
        scale = W / 15.0                      # 预测是"单/15min"，折算到窗口
        idle_by_zone: dict[int, list[Vehicle]] = {}
        for v in idle:
            idle_by_zone.setdefault(v.zone, []).append(v)

        zones = sorted({int(z) for z in next_demand} | set(idle_by_zone))
        D = {z: float(next_demand.get(z, 0.0)) * scale for z in zones}
        n = {z: float(len(idle_by_zone.get(z, ()))) for z in zones}

        if self.gain_mode == "hole":
            gain = self._hole_gain(D, n, travel_min)
        else:
            gain = {z: self._marginal(D[z], n[z]) for z in zones}

        # 只有"真缺车"的区才可能成为目标
        targets = [z for z in zones if gain[z] > 0.0]
        if not targets:
            return []
        targets.sort(key=gain.get, reverse=True)
        targets = targets[: self.top_targets]

        def loss_of(z: int) -> float:
            """从 z 抽走一辆车的机会成本（单）。"""
            if self.gain_mode == "hole":
                # 抽走最后一辆覆盖车才会真正丢掉该区的覆盖
                return 1.0 if (D[z] > 0.0 and n[z] <= 1.0) else 0.0
            return self._marginal(D[z], n[z] - 1.0)

        moves: list[tuple[Vehicle, int, float]] = []
        for _ in range(self.max_moves_per_step):
            best: tuple[float, Vehicle, int, float] | None = None
            for tgt in targets:
                g = gain[tgt]
                if g <= 0.0:
                    continue

                for src, cars in idle_by_zone.items():
                    if src == tgt or not cars or n[src] <= 0.0:
                        continue
                    loss = loss_of(src)
                    if loss >= 1.0:
                        continue                             # 源区本就吃不饱，别动
                    eta = self._eta(travel_min, src, tgt)
                    if eta > self.max_eta_min:
                        continue
                    fade = max(0.0, (W - eta) / W)
                    net = g * fade - loss
                    if net < self.min_net_gain:
                        continue

                    v = next(
                        (x for x in cars
                         if now - self._last_move_at.get(x.vid, -1e9) >= self.cooldown_min),
                        None,
                    )
                    if v is None:
                        continue
                    if best is None or net > best[0]:
                        best = (net, v, tgt, eta)
            if best is None:
                break

            _, vehicle, tgt, eta = best
            src = vehicle.zone
            moves.append((vehicle, tgt, eta))
            self._last_move_at[vehicle.vid] = now
            idle_by_zone[src].remove(vehicle)
            n[src] -= 1.0
            n[tgt] += 1.0
            if self.gain_mode == "hole":
                gain[tgt] = 0.0          # 补上一辆就不再是空洞
            else:
                gain[tgt] = self._marginal(D[tgt], n[tgt])
            self.n_moves += 1

        return moves


def make_policy(name: str, **kwargs) -> DispatchPolicy:
    """从配置构造策略；未知键忽略，缺失键走默认值。"""
    name = str(name).lower()
    max_wait = float(kwargs.get("max_wait_min", 30.0))

    if name == "greedy":
        return GreedyPolicy(max_wait_min=max_wait)

    if name == "forecast":
        return ForecastPolicy(
            max_wait_min=max_wait,
            service_time_min=float(kwargs.get("service_time_min", 12.0)),
            max_move_ratio=float(kwargs.get("max_move_ratio", 0.25)),
            min_demand_gain=float(kwargs.get("min_demand_gain", 0.3)),
            lookahead_steps=int(kwargs.get("lookahead_steps", 1)),
            mean_pickup_min=float(kwargs.get("mean_pickup_min", 5.0)),
        )

    if name == "marginal":
        return MarginalPolicy(
            max_wait_min=max_wait,
            service_time_min=float(kwargs.get("service_time_min", 12.0)),
            mean_pickup_min=float(kwargs.get("mean_pickup_min", 5.0)),
            window_min=float(kwargs.get("window_min", 15.0)),
            lookahead_steps=int(kwargs.get("lookahead_steps", 1)),
            min_net_gain=float(kwargs.get("min_net_gain", 0.5)),
            max_moves_per_step=int(kwargs.get("max_moves_per_step", 2)),
            max_eta_min=float(kwargs.get("max_eta_min", 15.0)),
            cooldown_min=float(kwargs.get("cooldown_min", 45.0)),
            gain_mode=str(kwargs.get("gain_mode", "queue")),
        )

    raise ValueError(f"未知策略: {name}")