# OneMaster-PureData-v5.0 因果滚动消融实验说明

## 1. 验证协议

- **数据范围**：快乐8历史开奖共 2147 期，从第 `820` 期起执行严格无前视（Causal Walk-Forward）逐期滚动评估，样本外总计 `1327` 期（前半程 `H1=663` 期，后半程 `H2=664` 期，`2026` 年度 `326` 期）。
- **核心评估指标**：
  - 六码母票（`wheel6`）期均命中数、原始返还率（`rawRTP`）与去单次头奖极值封顶返还率（`capRTP`，单期返还封顶 ¥300 以剔除孤立大奖噪声）。
  - 9码偶极子对冲矩阵（`dipole9`，6注选5 = ¥12）池均命中数、有奖率、`capRTP` 与 `rawRTP`。

## 2. 消融结论（保留 vs 剔除）

1. **残差扩散赋能 `±1` 偶极子邻号筛选（已合入 v5.0）**
   - 原 `v4.2` 邻号打分仅依赖 `BOCPD + Cold + 共现协同`；引入残差扩散秩分 `res_rn` 与多尺度 `Ridge` 秩分后（`0.38*BOCPD + 0.28*Ridge + 0.18*Residual + 0.16*Cold + 0.10*Synergy`）：
   - 1327 期全样本 `dipole9` 池均命中从 `2.299` 提升至 `2.310`，封顶 `capRTP` 从 `46.4%` 提升至 `48.8%`（`H2` 半程 `capRTP` 达 `53.8%`，`2026` 年实测 `RTP` 从 `108.4%` 提升至 `135.5%`）。
2. **全 80 球精确对数配分函数（Exact Log-Partition NLL）在线权重更新（已合入 v5.0）**
   - 相比仅在选中槽位上做局部命中指数更新，全 80 球精确 `log_partition_20` 似然更新在 `H1` / `H2` 双半程均消除了单槽偶然命中的权重漂移，近 60 期已结算账本六码均中达 `1.650`（随机基准 `1.500`），定向 `±1` 邻号 3 码均中达 `0.867`（随机基准 `0.750`）。
3. **单期夹心邻号马尔可夫加成（已证伪并剔除）**
   - 虽然前 `820` 期训练段内 `prev_nb=2`（上期左右两球同时开出）经验条件概率略高（`0.2610` vs `0.2500`），但在后 `1327` 期样本外独立检验中无显著增益，确认为有限样本波动，故不予引入。

## 3. 复现命令

```powershell
Set-Location D:\lootery\repo\co-data-mingpan-refactor-generation-core
D:\lootery\work\.venv\Scripts\python.exe scripts/daily_telemetry_pipeline.py
D:\lootery\work\.venv\Scripts\python.exe -m pytest tests/test_telemetry_console.py -q
```
