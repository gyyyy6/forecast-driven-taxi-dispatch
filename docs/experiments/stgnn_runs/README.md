# STGCN 六次对照运行归档（2026-12-08，Colab T4）

对应 `docs/review_response.md` §2.1 / §2.4 / §4.3。原始包 `stgnn_results.zip`
（0.95 MB，20 个文件）已解压到工作区 `colab_results/`，本目录只收录**体积小、
可审计**的部分：每次运行的 `metrics.json`（指标）与 `run.json`（环境/超参/图来源）。

## 未收录：`*_adjacency.npy`

六个 277 KB 的邻接矩阵**与 `data/release_2023-01/graph/` 下的文件逐字节相同**，
无需重复入库。校验（MD5 前 12 位）：

| 运行 | 实际使用的图 | MD5 前 12 位 | 对应发布包文件 |
| --- | --- | --- | --- |
| `r0_legacy` | 二次归一化（bug 现场） | `1644006fb690` | `adjacency_doublenorm.npy` |
| `r1_bugfix` | 正确（全月） | `a53b13ea9b43` | `adjacency.npy` |
| `r2_clean` | 训练期（无泄漏） | `9d932a0a238e` | `adjacency_trainonly.npy` |
| `r3_det_a` | 训练期 | `9d932a0a238e` | 同上 |
| `r3_det_b` | 训练期 | `9d932a0a238e` | 同上 |
| `r4_struct` | 训练期 | `9d932a0a238e` | 同上 |

## 复现

```bash
%run notebooks/colab_run_all.py --only stgnn --download
```

种子 42、`batch_size=32`、`epochs=100`、`patience=10`、`hidden_channels=64`、
`seq_len=12`、`lr=1e-3`，`torch 2.14.1+cu130` / Tesla T4 /
`CUBLAS_WORKSPACE_CONFIG=:4096:8`。

## 结果

见 `summary.md`。三条要点：

1. **修二次归一化 +0.0966 MAE（变差）** —— bug 恰好压住了近完全图上的全局混洗；
2. **消除 OD 泄漏 +0.0389 MAE（≈0）** —— 与 §2.5 本机量化一致（非对角相关 0.9987）；
3. **结构修正 −0.9730 MAE / −3.80pp WAPE** —— 唯一实质改善，增益来自节点嵌入与拼接读出。

`r2` / `r3a` / `r3b` 的 MAE 均为 `5.1550385914256385`，到双精度末位相同。
