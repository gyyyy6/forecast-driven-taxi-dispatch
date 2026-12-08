# 基于时空图神经网络的网约车需求热点预测与轻量级闭环调度仿真

> 机器学习高级技术及应用 · 10 周课程项目

本项目以 NYC TLC **High Volume For-Hire Vehicle (HVFHV)** 数据为基础，构建一条从原始数据到可视化看板的闭环流水线：

```text
HVFHV 原始数据
   → 15min × Taxi Zone 需求面板
   → 特征工程（严格防泄漏）
   → 需求预测（LightGBM / 轻量 STGCN）
   → 预测结果驱动调度（SimPy）
   → Streamlit 可视化看板
```

## 1. 团队分工与算力约束

| 成员 | 硬件 | 主要职责 | 代码约束 |
| --- | --- | --- | --- |
| A（主机） | RTX 4060 8G + 16G RAM | 数据清洗、全量特征工程、STGCN/Graph WaveNet 训练 | `batch_size` 默认 16，可试 32；序列长度 12 |
| B（轻薄本） | Intel Ultra 5 集显 + 16G RAM | SimPy 仿真、调度策略、Streamlit 前端 | 只读小样本与预测结果 `.parquet`，不跑全量训练 |
| C（副机） | GTX 1660 Ti 6G + 16G RAM | LightGBM 基线、消融实验、调参 | 默认 `batch_size=16`、`seq_len=12`；LightGBM 优先 CPU |

> 约定：深度学习训练只允许在 A 上进行；B 的机器不得加载全量面板。

## 2. 数据

- 数据源：<https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page> → *High Volume For-Hire Vehicle Trip Records*
- 空间粒度：`Taxi Zone ID`（1–263）
- 时间粒度：15 分钟
- 需求定义：某 `(timestamp, zone_id)` 内，以 `PULocationID` 计的**上车订单数**
- 建议同时下载：
  - Taxi Zone Lookup（`taxi_zone_lookup.csv`）
  - Taxi Zone Centroids / Shapefile（仿真距离计算与地图展示）

下载后将原始 `.parquet` 放到：

```text
data/raw/fhvhv_tripdata_2023-01.parquet
data/raw/taxi_zone_lookup.csv
data/raw/taxi_zones/  (taxi_zones.shp + .dbf/.shx/.prj)
```

> 默认配置对应 2023-01 单月数据，时间区间为 [2023-01-01, 2023-02-01)。
> 当前配置指向 `data/raw/taxi_zones/taxi_zones.shp`；若文件放在其他位置，请修改 `paths.zone_shapefile`。

> 质心文件需包含 `LocationID` + (`lat`,`lon`) 或 (`X`,`Y`)。若 TLC 只提供 shapefile，可用 geopandas 生成：
>
> ```python
> import geopandas as gpd, pandas as pd
> gdf = gpd.read_file("data/raw/taxi_zones/taxi_zones.shp")
> c = gdf.to_crs(2263).geometry.centroid
> c = gpd.GeoSeries(c, crs=2263).to_crs(4326)
> pd.DataFrame({"LocationID": gdf["LocationID"], "lat": c.y, "lon": c.x}).to_csv(
>     "data/raw/taxi_zone_centroids.csv", index=False
> )
> ```

> 2023-01 数据下载、清洗结果、SHA256 校验和复现命令见 [`docs/data_status_2023-01.md`](docs/data_status_2023-01.md)。

**`data/` 已被 `.gitignore` 忽略，任何数据、模型权重都不允许提交到 Git。**

## 3. 快速开始

推荐 Python **3.11**（PyTorch / PyG 生态兼容性最好；当前机器为 3.13，仅跑 LightGBM/仿真没问题）。

```powershell
# 1) 虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
# 成员 A 额外安装（按官网选择 CUDA 12.x）
pip install -r requirements-torch.txt

# 2) 生成需求面板
python -m src.data.make_dataset --config configs/default.yaml

# 2.1) 提取小样本（成员 B/C）
python -m src.data.make_sample --config configs/default.yaml

# 3) 特征工程
python -m src.features.build_features --config configs/default.yaml

# 4) LightGBM 基线
python -m src.models.train_lgbm --config configs/default.yaml

# 5) STGCN（仅成员 A）
python -m src.models.train_stgnn --config configs/default.yaml

# 6) 生成统一格式预测结果
python -m src.models.predict --config configs/default.yaml --model lgbm

# 7) 闭环调度仿真
python -m src.simulation.env --config configs/default.yaml --policy forecast

# 7.1) 仿真诊断（逐次反事实 / headroom / Oracle 上界），s002+s003 × 8 seed，约 40 秒
python -m src.simulation.diagnostics --config configs/default.yaml \
  --suite s002,s003 --seeds 8 --cf-moves 300 \
  --start "2023-01-01 00:00" --end "2023-01-02 00:00"

# 7.2) 绝对边际调度器实验（阈值扫描、无信号对照）
python -m src.simulation.experiment_marginal --suite s002,s003 --seeds 8

# 8) 可视化（交互看板）
streamlit run src/visualization/app.py

# 8.1) 报告用静态图（各自独立、只读，约 2–5 秒）
python -m src.visualization.plot_headroom        # fig3 闲置/拒单错峰
python -m src.visualization.plot_hole_eta        # fig4 空洞 ETA 分布
python -m src.visualization.plot_feasible_region # fig5 四条件可行域
```

## 4. 目录结构

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── requirements-torch.txt
├── data/                     # gitignored：raw / interim / processed
│   ├── raw/
│   ├── interim/
│   └── processed/            # .parquet 面板、特征、预测、仿真结果
├── notebooks/                # EDA 与实验
├── src/
│   ├── config.py             # YAML 配置加载 + 路径解析
│   ├── data/
│   │   └── make_dataset.py   # HVFHV → 15min × zone 面板
│   ├── features/
│   │   └── build_features.py # 滞后、滑窗、日历特征
│   ├── models/
│   │   ├── train_lgbm.py
│   │   ├── train_stgnn.py
│   │   ├── stgnn.py
│   │   └── predict.py
│   ├── simulation/
│   │   ├── env.py                  # SimPy 离散事件仿真（--diagnostics 只加观测）
│   │   ├── policy.py               # Greedy / Forecast / Marginal（绝对边际）
│   │   ├── scenarios.py            # s001–s004 场景定义
│   │   ├── make_fixture.py         # 生成与订单流同量纲的预测 fixture
│   │   ├── diagnostics.py          # 逐次反事实 / headroom / Oracle 上界 / 覆盖空洞
│   │   └── experiment_marginal.py  # 阈值扫描与无信号对照
│   └── visualization/
│       ├── app.py                  # Streamlit + Plotly/Folium
│       ├── plot_metrics.py         # fig1 / fig2 模型对比与消融
│       ├── plot_headroom.py        # fig3 错峰图
│       ├── plot_hole_eta.py        # fig4 空间互斥
│       └── plot_feasible_region.py # fig5 四条件可行域（核心结论图）
├── configs/
│   └── default.yaml
└── docs/
    ├── api_contract.md
    ├── report_summary.md           # 摘要/结论段（约 330 字）+ 图表对应表
    ├── experiments/
    │   ├── diagnostics.md          # 诊断栈口径与合并说明
    │   └── marginal.md             # 绝对边际调度器实验与四条件
    └── figures/                    # fig1–fig5，300 dpi
```

## 5. 时间切分与防泄漏（硬性规范）

- **严禁随机划分**，一律按 `timestamp` 排序后切分：前 70% 训练、中 15% 验证、后 15% 测试。
- 滞后特征只能使用 `t-1, t-2, ...`；滚动统计必须先 `shift(1)` 再 `rolling`。
- 标准化 / 归一化统计量只能由**训练集**计算，再应用到验证集与测试集。
- 不做跨时间随机插值、不把测试期信息回填到特征。
- 所有中间文件使用 `.parquet`（`zstd` 压缩），禁止用 CSV 传输大文件。

## 6. 接口契约

详见 [`docs/api_contract.md`](docs/api_contract.md)。核心两条：

- 数据 → 模型：`timestamp`, `zone_id`, `demand`, `feature_*`
- 模型 → 仿真：`timestamp`, `zone_id`, `predicted_demand`

## 7. 协作规范

- `main` 只保留可运行版本；每人从 `dev` 拉 `feature/<name>` 分支开发。
- 提交前检查：不含 `data/`、`.pth`、`.venv/`、密钥。
- 大文件通过网盘 / 群文件共享，Git 仓库只放代码与文档。
- 每次实验记录：数据时间范围、特征版本、超参数、随机种子、验证集指标。

### 成员 B/C 任务书

- [成员 B：SimPy 仿真与 Streamlit 看板](docs/tasks/member_b.md)
- [成员 C：LightGBM 基线、消融与调参](docs/tasks/member_c.md)
- [任务总览与接口契约](docs/tasks/README.md)

## 8. 十周里程碑（建议）

| 周次 | 目标 |
| --- | --- |
| 1 | 仓库、数据下载、字段理解、需求面板 |
| 2 | EDA、时间/空间分布、异常值处理 |
| 3 | 特征工程 + 时间切分 + LightGBM 基线 |
| 4 | 消融实验、滞后窗口与损失函数对比 |
| 5 | 图构建（邻接矩阵）、STGCN 跑通 |
| 6 | 模型调优、预测误差分析 |
| 7 | SimPy 环境与 Greedy 策略 |
| 8 | Forecast-driven 预调度与对比实验 |
| 9 | Streamlit 看板、端到端联调 |
| 10 | 报告、答辩材料、代码整理 |

## 9. 仿真诊断与结论复现

项目的主结论不来自模型指标，而来自三套**只读观测**与一组**受控对照**。全部命令见
§3 的 7.1–8.1，产物与口径见 [`docs/experiments/diagnostics.md`](docs/experiments/diagnostics.md)、
[`docs/experiments/marginal.md`](docs/experiments/marginal.md)。摘要与结论段落在
[`docs/report_summary.md`](docs/report_summary.md)。

| 想回答的问题 | 跑什么 | 看什么 |
| --- | --- | --- |
| 预测精度值多少钱 | `diagnostics`（含完美信息对照） | `diag_summary*.parquet` 的 `served_rate` |
| 每次移动到底赚不赚 | `diagnostics`（逐次反事实） | `cf_positive_share` ≈ 0.6% |
| 有没有可利用的头寸 | `diagnostics`（Oracle 上界） | `oracle_delta_pp_ub` +0.18~0.32pp |
| 闲置与缺口是否错峰 | `plot_headroom` | `fig3`，逐时 ρ = −0.71 |
| 空洞到底多远 | `plot_hole_eta` | `fig4`，中位 56.1 min |
| 四条件能否同时成立 | `plot_feasible_region` | `fig5`，交集 0 / 24 小时 |
| 提升是真是假（单窗口噪声） | `cv_eval` | 折间 std 0.278 MAE vs 种子噪声 0.005 |
| 预测做到零误差还亏不亏 | `experiment_signal` | oracle 仍 −0.26pp（s002） |
| A6/A7 的维度混淆 | `run_calendar_sweep` | 日历单列平均 Δ vs zone_id 单列 Δ |

注意事项（踩过的坑，务必遵守）：

1. **信号必须与订单流同量纲。**`fixture_pred_day_s00X.parquet` 已按场景抽稀；若直接喂
   `predictions/pred_test.parquet`（全量），缺口被放大数十倍，策略会每片撞满配额。
2. **快照必须早于挪车。**`env.py` 在 `_diag_loop` 里先落快照再进 `_reposition_loop`；
   改顺序会让逐次反事实的初值失真。
3. **总量统计回 15 分钟明细做 sum**，不要先按小时平均再求和（会缩水约 4 倍）。
4. `data/` 全部 gitignored；换机器需先按 §2 准备数据并跑 7.1 之前的步骤。

## 10. 推送到 GitHub

在 GitHub 网页新建**空仓库**（不要勾选自动生成 README），然后：

```powershell
git remote add origin https://github.com/<你的用户名>/<仓库名>.git
git push -u origin main
git push origin dev
```

首次推送会要求登录。也可使用 SSH：

```powershell
ssh-keygen -t ed25519 -C "your_email@example.com"
# 将 ~/.ssh/id_ed25519.pub 添加到 GitHub → Settings → SSH and GPG keys
git remote add origin git@github.com:<你的用户名>/<仓库名>.git
```
