# Colab 训练指南（GPU 侧全部工作）

> 适用场景：本机不跑任何训练负载，所有需要算力的实验都在 Colab 上完成。
> 对应 `docs/review_response.md` 的 §2.1（邻接矩阵 bug）、§2.4（STGCN 结构）、
> §4.2（slot96 + 空间特征）、§4.3（可复现性）。

## 0. 零上传：只需要一个笔记本

| 文件 | 说明 |
| --- | --- |
| `notebooks/colab_stgnn_full.ipynb` | 拖进 Colab 直接跑，**不需要上传任何数据** |

数据从公开仓库拉取。`data/release_2023-01/` 里已入库：面板、特征长表、
质心表，以及三个各 277 KB 的邻接矩阵。唯一没入库的 53 MB `feature_tensor.npy`
由 `notebooks/colab_setup.py` 在 Colab 上从面板确定性重建（约 40 秒）。

> 备选：若网络无法访问 GitHub，可用 `colab_bundle.zip`（37.9 MB，代码+数据全带）
> 走上传路线，第 2 单元换成解压即可。

## 1. 一次性准备

1. 打开 https://colab.research.google.com → 「上传」→ 选 `.ipynb`
2. 菜单「运行时 → 更改运行时类型」→ 硬件加速器选 **T4 GPU**
3. 顺序跑单元；第 3 单元是**冒烟测试，必须通过再往下**

## 2. 六个运行各自在回答什么

| tag | 邻接矩阵 | 结构 | 对照意义 |
| --- | --- | --- | --- |
| `r0_legacy` | `adjacency_doublenorm.npy`（自环 0.6676） | 旧 | 复现历史 MAE 4.4314，确认 bug 现场 |
| `r1_bugfix` | `adjacency.npy`（自环 0.5019） | 旧 | 只修 bug，量化它单独值多少 |
| `r2_clean` | `adjacency_trainonly.npy` | 旧 | 只去泄漏，预期 ≈0（见下） |
| `r3_det_a` | 同上 | 旧 | 同种子第 1 次 |
| `r3_det_b` | 同上 | 旧 | 同种子第 2 次，两次 MAE 应逐位相同 |
| `r4_struct` | 同上 | 因果 + 拼接读出 + 节点嵌入 | 结构修正的收益 |

### 关于 `r2_clean`：泄漏存在但基本无害（已在本机量化）

用**训练期订单**（≤ 2023-01-22 16:45，1,270 万行）重建 hybrid 图，
与原来的全月图（1,848 万行）对比：

| 指标 | 数值 |
| --- | --- |
| 非对角元 Pearson 相关 | **0.9987** |
| 每行 top-8 邻居重合 | **7.97 / 8**（最少 7） |
| 完全相同的行 | **255 / 263** |
| 自环权重 | 0.5019 → 0.5019（不变） |
| 单边最大变化 | 0.0625 |

解读：OD 图是**结构先验**（哪两个区之间有往来），不是时序信号，
少算 30% 的订单几乎不改变它的形状。所以：

- 「图用了测试期 OD」这条批评**成立但要降级**：泄漏确实存在，量级可忽略；
- 真正让历史 STGCN 结果不可引用的是**二次归一化 bug**（自环 0.5019→0.6676，
  邻域聚合权重 0.498→0.332，偏差 33%），不是泄漏。

`r2_clean` 的存在是为了把这句话从"我认为"变成"我测了"。

## 3. 跑完回传

第 6 单元会自动下载两个 zip：

- `stgnn_results.zip`：`summary.md`（对比表 + 关键差值）+ 每次运行的
  `metrics.json` / `run.json` / `adjacency.npy`
- `cv_results.zip`：`cv_summary.json` / `cv_folds.parquet`

把这两个 zip 丢回项目根目录，我会把它们并进 `docs/review_response.md`
与报告表格。

## 4. 断线了怎么办

每次运行结束就落一份 `colab_results/<tag>_metrics.json`，所以已完成的部分不会丢。
重连后跳过第 2 单元（数据还在 `/content/forecast-driven-taxi-dispatch`），直接补跑缺的：

```bash
python notebooks/colab_stgnn_runner.py --runs r4_struct
```

若整个运行时被回收，重新上传 bundle 从头跑，但可以先只跑关键的三个：

```bash
python notebooks/colab_stgnn_runner.py --runs r0_legacy,r1_bugfix,r4_struct
```

## 4.5 一条命令跑完（推荐，2026-12-08 起）

分单元手动跑有个致命问题：**免费版 Colab 空闲约 90 分钟就回收虚拟机，
磁盘上的一切消失**。2026-12-08 已经因此整批丢掉一次结果
（STGCN 15 min + CV 30 min 全部白跑，`repo 存在: False`）。

`notebooks/colab_run_all.py` 把流程切成三段，**每段结束立刻打包下载 + 打印数字摘要**，
不依赖任何云盘（Drive 授权在部分环境拿不到）：

```python
!rm -rf /content/forecast-driven-taxi-dispatch
!git clone -q https://github.com/gyyyy6/forecast-driven-taxi-dispatch.git /content/forecast-driven-taxi-dispatch
%cd /content/forecast-driven-taxi-dispatch
!pip -q install "pyyaml>=6.0" "lightgbm>=4.3" 2>&1 | tail -2
%run notebooks/colab_run_all.py --download
```

- **必须用 `%run` 不能用 `!python`**：`files.download()` 依赖内核与前端的 comm 通道，
  子进程里没有，会静默失败
- 阶段可拆：`--only stgnn` / `--only cv`；已有产物自动跳过，`--force` 强制重跑
- 断了重连后重跑同一条命令，已完成的阶段会打印 `[skip]`，不用重跑
- 每段结束会打印 `----- 结果摘要 -----` 的 JSON（同时写入 `/content/results_digest.json`），
  即使 zip 丢了，关键数字仍在输出里可复制
- 想要 Drive 备份就加 `--drive-dir /content/drive/MyDrive/hvfhv_results`（可选）

## 4.6 已修的坑：zip 自包含导致"卡在打包"

旧版 `colab_stgnn_runner.py` 把 zip 写到 `colab_results/` 里面，
而 `shutil.make_archive` 是 `os.walk` 边遍历边写——目标 zip 会把自己也收进去
并持续增长，表现为"表格已经打印完，但单元格一直不结束"（实测卡了 4 分钟以上）。

现在 zip 写到 `OUT.parent`，并新增 `--no-zip` 交给调用方统一打包。

## 5. 常见故障

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `cuda False` | 运行时类型还是 CPU | 改成 T4，重跑第 1 单元 |
| `邻接矩阵形状与区域数不符` | 准备没跑完 | 重跑第 2 单元 |
| `特征表缺少 ['slot_sin']` | CV 用了旧特征表 | 加 `--features data/processed/features_spatial.parquet` |
| `r3_det_a` 与 `b` 的 MAE 不同 | 确定性未生效 | 检查 `run.json` 里 `cublas_workspace_config` 是否为 `:4096:8` |
| 显存不足 | batch 32 太大 | 加 `--batch-size 16` |
| `找不到 data/release_2023-01` | clone 不完整 | 重新 clone，确认仓库含 `data/release_2023-01/` |
| 表格已打印但单元格不结束 | zip 自包含（已修） | 拉最新代码；或加 `--no-zip` |
| 重连后 `repo 存在: False` | 空闲 90 分钟被回收 | 用 §4.5 的一条命令重跑，产物落 Drive |

## 6. 本机侧已完成（无需 GPU）

- `src/features/build_spatial_features.py`：slot96 + 全市/邻域滞后，1.7 秒跑完，
  产物 `features_spatial.parquet`（17.5 MB，27 列）已打进 bundle
- `src/features/graph.py`：`--od-start/--od-end` 时间截断，消除 OD 泄漏
- `adjacency_trainonly.npy` / `adjacency_doublenorm.npy`：两个对照图已生成
- `src/models/cv_eval.py`：注册 `spatial` / `spatial_add` / `spatial_tw` 三个新臂
