# 仿真诊断增量：合并说明与运行手册

> 目标：在不改动任何调度逻辑的前提下，给现有仿真加三样只读观测 ——
> **逐次移动反事实**、**空闲车时（headroom）**、**Oracle 上界**。

## 1. 文件清单

| 文件 | 性质 | 冲突风险 |
| --- | --- | --- |
| `src/simulation/diagnostics.py` | **新增**，约 800 行 | 无（全新文件） |
| `env.py` 改动 | 44 行新增、0 行修改 | 仅第 1 个 hunk（`parse_args`）可能撞车 |
| `docs/figures/fig3_headroom_paradox.png` | 出图产物（`plot_headroom.py` 生成） | 无 |

> 增量已直接提交进 `main`，队友用 `git pull` 取，不再需要 patch 文件；
> 若仍需离线补丁，随时 `git diff <base>..HEAD -- src/simulation/env.py` 重新导出。

`env.py` 只加了 4 个 hunk：

1. `parse_args()` 末尾 → `--diagnostics`（1 行参数 + help）
2. `DispatchSimulation.__init__` 末尾 → `self._diag` / `self.diag_snapshots` + `enable_diagnostics()`
3. 新增 `_diag_loop()` 方法（只读快照），并在 `run()` 里按开关注册
4. `main()` → 收集 `sims`、按开关 `enable_diagnostics()`、末尾调用 `report_from_sims`

**没有修改**任何一行既有逻辑：`_request`、`_reposition_loop`、策略、指标计算都没动。

## 2. 合并顺序

推荐：**先合并队友的 `--demand-from`，再把本增量叠上去。**

```bash
# 队友的修复已经在 dev 上
git checkout dev && git pull
git apply --3way env_diagnostics.patch       # diagnostics.py 直接拷贝，不参与 patch
cp <本机>/src/simulation/diagnostics.py src/simulation/diagnostics.py
```

若 `git apply` 报冲突，99% 出在 hunk 1。手工处理即可：在 `parse_args()` 的
`return p.parse_args()` 之前补两行

```python
    p.add_argument("--diagnostics", action="store_true",
                   help="只读诊断：逐次移动反事实 / 空闲车时 / Oracle 上界（不改变调度行为）")
```

其余 3 个 hunk 若也冲突（大概率不会，除非队友动了 `__init__`），按第 1 节的
四个位置逐块粘贴即可，块与块之间没有依赖。

**反向顺序（先上诊断，队友后合）同样安全**：队友改的是
`load_demand` / `generate_requests` / `--demand-from` / `main` 里装载需求那几行，
与上述四个位置不重叠。

## 3. 合并后必须做的两个自检

```bash
# (a) 两臂仍然逐位相同（隔离没有被诊断代码破坏）
python -m src.simulation.env --config configs/default.yaml \
  --start "2023-01-01 00:00" --end "2023-01-01 06:00" \
  --pred data/processed/simulation/fixture_pred_day_s002.parquet --policy both
# 打开诊断前后，greedy/forecast 的 total_requests、deadhead_km 应完全不变

# (b) 快照时序：被移动的车在快照里必须仍是空闲（说明快照早于挪车）
#     已内置校验脚本片段，见 §6
```

## 4. 运行

```bash
# 批量：s002 + s003 × 8 seeds，约 40 秒
python -m src.simulation.diagnostics --config configs/default.yaml \
  --suite s002,s003 --seeds 8 --cf-moves 300 \
  --start "2023-01-01 00:00" --end "2023-01-02 00:00" \
  --out-dir data/processed/simulation/diagnostics

# 单次仿真内打开诊断（两臂对比，产出在 simulation_dir）
python -m src.simulation.env --config configs/default.yaml \
  --start "2023-01-01 00:00" --end "2023-01-02 00:00" \
  --pred data/processed/simulation/fixture_pred_day_s002.parquet \
  --policy both --diagnostics
```

常用开关：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--request-source` | `real` | `real`=订单来自真实面板（等价 `--demand-from`），`pred`=旧口径 |
| `--demand-scale` | 从场景名解析 | `s002` → 0.02 |
| `--signal-scale` | 1.0 | **原始预测文件必须填 0.02**，否则量纲差 50 倍，缺口被放大 |
| `--cf-moves` | 300 | 每个 seed 采样多少次反事实 |
| `--idle-radius` | 7.5 | "接得到"半径，用于判定无效空闲 |
| `--no-oracle` | off | 跳过 oracle |

> 注意：`fixture_pred_day_s00X.parquet` 本身就是 `sample_day × scale`，与订单流同源，
> 所以用它当信号 = **完美信息臂**（MAE≈0）。要跑 STGCN 臂，把 `--pred` 指向真实预测并配
> `--signal-scale 0.02`。

## 5. 产出与口径

| 文件 | 内容 |
| --- | --- |
| `diag_moves_all.parquet` | 逐次移动：`gain_target` / `loss_source` / `delta_other` / `delta_served` |
| `diag_headroom_all.parquet` | 每 15 分钟：`n_idle` / `idle_veh_min` / `wasted_veh_min` / `n_requests` / `n_rejected` / `reject_rate` |
| `diag_summary.parquet` | 每 (场景, 策略, seed) 一行 |
| `diag_summary_by_scenario.parquet` | 跨 seed 的 mean/std |
| `diag_oracle_<policy>.json` | 两个上界（仅 `env.py` 入口产出） |

三个口径必须写进报告：

- **逐次反事实是局部精确、全局保守**：只回放 30 分钟窗口，因此**系统性低估**损失
  （实测约捕捉到全天损失的 1/3）。别拿它的绝对值对齐全天 Δ，看 `positive_share` 和符号。
- **`oracle_delta_pp_ub_loose` 是极松上界**：假设每挪一车就能救一单，不扣源区损失。
- **`oracle_delta_pp_ub` 是紧上界**：只允许移动"本片自用后的余量"，并按到达时刻折价。
  这是唯一可用来判断"有没有头寸"的数。

## 5.1 出图：运力与缺口的时空错峰

```bash
python -m src.visualization.plot_headroom \
  --scenario s002 --policy greedy        # 默认读 diagnostics 目录下的 headroom 表
```

产出 `docs/figures/fig3_headroom_paradox.png`（双轴：左轴空闲车数、右轴拒单数）。
口径要点：**曲线用跨 seed 的小时均值，总量统计必须回到 15 分钟明细表做 sum**，
否则"先平均再求和"会把车·时缩水 4 倍。服务率一律取 `diag_summary.parquet`，
不要从 headroom 分片反算（第一个 15 分钟不在任何分片内）。

实测（s002 ×0.02，greedy 臂，8 seed）：闲置高峰 06:00–11:00 约 139 辆，
同期拒单近乎为 0；拒单高峰 00:00–01:00 达 160 单/15min，同期只有 1 辆车可调。
逐小时 ρ = −0.71。

## 5.2 出图：覆盖空洞到最近闲车的距离（空间互斥）

```bash
python -m src.visualization.plot_hole_eta --scenario s002
```

调用 `diagnostics.coverage_holes()`：逐片找出"有需求、但 `max_wait_min` 半径内
无任何空闲车"的区（判定与 `GreedyPolicy.assign` 一致），并对每个空洞求**最近**
空闲车的行程时间。产出 `docs/figures/fig4_hole_eta.png` 与
`data/processed/simulation/hole_eta_<scenario>.parquet`。

s002 前 12 小时：空洞区次 3,642，其中 1,964 次发生在全城无空闲车的时刻，其余
1,678 次有车可调但最近 ETA 中位数 **56.1 分钟**（p25 42.1 / p75 77.8），
≤15 分钟可赶到的 **0 次**，≤45 分钟也只有 31.9%。

## 6. 快照时序自检

```python
import numpy as np, pandas as pd
from src.config import load_config, resolve
from src.simulation.env import DispatchSimulation, load_geo, load_demand, generate_requests
from src.simulation.policy import make_policy

cfg_all = load_config("configs/default.yaml"); cfg = dict(cfg_all["simulation"])
start, end = pd.Timestamp("2023-01-01"), pd.Timestamp("2023-01-01 12:00")
h = (end - start).total_seconds() / 60
geo = load_geo(cfg_all["paths"]["zone_centroids"], 1, 263)
dem = load_demand(resolve("data/processed/simulation/fixture_pred_day_s002.parquet"), start, end, 1, 263)
rng = np.random.default_rng(42); req = generate_requests(dem, rng)
first = dem.iloc[:4].sum(axis=0).to_numpy(float)
init = rng.choice(geo.zones, size=200, p=first / first.sum())
sim = DispatchSimulation(req, init, geo, make_policy("forecast", **cfg), cfg, start, h)
sim.enable_diagnostics(); sim.run(dem.index, dem)

snap = {s["time_min"]: s for s in sim.diag_snapshots}
bad = sum(1 for m in sim.reposition_events
          if (t := (m["time"] - start).total_seconds() / 60) in snap
          and snap[t]["free_at"][m["vehicle_id"]] > t + 1e-9)
print("快照晚于挪车的次数（应为 0）:", bad)
```
