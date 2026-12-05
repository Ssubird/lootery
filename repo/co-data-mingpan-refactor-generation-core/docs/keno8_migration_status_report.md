# co-data-mingpan Keno8 迁移与运行验收报告

生成日期: 2026-05-13

## 1. 当前结论

新仓 `F:/桌面/彩票预测/co-data-mingpan` 已经可以独立运行 focused Keno8 主流程。

- 三线主报告效果与旧项目关键报告一致。
- `iztro` 最小运行包已在 `vendor/iztro/`，doctor 检查通过。
- codex Stage2 必要 JSON 已通过 `reports/local_inputs/codex_stage2/` 接入。
- 残差注意力当前是新仓 native 8 源 ML 线；旧项目 20 源 residual 已作为结构化 reference 接入，但尚未 native 复刻。
- 新仓不依赖旧的大实验脚本包，不 import 禁用实验模块。

## 2. 本次运行情况

已执行命令:

```powershell
python -m co_data_mingpan.cli daily --game keno8
python -m co_data_mingpan.cli backtest --game keno8 --window 40
python scripts/doctor.py
python -m pytest --durations=10 -q
git diff --check
```

运行结果:

- daily report: OK
- residual report: OK
- backtest report: OK
- doctor: OK
- pytest: `19 passed in 20.30s`
- git diff check: OK

`doctor` 关键检查:

- raw history: `1942 rows`
- predict data: `1933 rows`
- three-line archive: `latest_validation_period=2026121, expected=2026121`
- forbidden imports: OK

## 3. 数据范围

当前日报目标:

- target period: `2026122`
- target date: `2026-05-12`
- history count: `1942`
- predict rows: `1933`
- same chart count: `31`
- same mutagen count: `194`

说明:

- `same_mutagen_count=194` 已修正为旧仓口径，即完整日/时四化集合相等。
- 旧错误口径曾按任意四化交集统计，会放大到 `1932`，现在已修正。

## 4. 三线主报告对齐结果

新仓日报文件:

- `reports/daily_keno8/keno8_daily_prediction_report.json`
- `reports/daily_keno8/keno8_daily_prediction_report.md`

旧仓对齐基准:

- `gemini_action_predict/reports/fusion_meta_experiment/keno8_mingpan12_data_line_fusion.json`
- `gemini_action_predict/reports/fusion_meta_experiment/keno8_integrated_live_report.md`

三线结果:

| 线 | 新仓 pool12 | 验证 avg/ge5/ge4/zero/min | 与旧仓 |
|---|---|---:|---|
| 命盘线 | `65-43-05-14-27-36-50-06-01-32-03-04` | `3.375/6/17/0/1` | 一致 |
| 数据线 | `18-08-09-69-19-39-20-48-33-07-01-02` | `3.6/9/22/0/1` | 一致 |
| 融合线 | `18-19-09-08-07-20-69-06-39-17-33-43` | `3.925/13/23/0/1` | 一致 |

结论:

- 三线主推号码与旧项目完全一致。
- 三线验证指标与旧项目完全一致。
- 当前新仓用 `archive_three_line_report` 保持旧主线效果，且 doctor 会检查 archive 是否对齐到当前 target 前一期。

## 5. 残差注意力线

新仓当前 residual:

- source: `residual_attention_ml`
- pool12: `47-26-57-54-41-19-62-78-64-13-51-22`
- validation: `avg=3.75`, `ge5=9`, `ge4=21`, `zero=0`, `min=1`, `max=8`
- feature shape: `[14640, 30]`
- source names:
  - `mingpan_line`
  - `data_line`
  - `fusion_line`
  - `residual_attention_reference`
  - `codex_target20`
  - `codex_pool_quant`
  - `codex_pool_super`
  - `codex_pool_cold`

旧项目 residual reference:

- legacy target: `2026117`
- source count: `20`
- legacy pool12_ge5: `02-42-40-24-56-23-01-41-03-77-10-04`
- legacy validation: `avg=3.5882`, `ge5=10`, `ge4=16`
- `matches_current_target=False`

结论:

- 新仓 residual 当前结果不是旧 20 源 residual 的 native 复刻。
- 旧 20 源 residual 已被结构化解析并写入新报告，作为 reference，且明确 target 不一致。
- 不应声称 residual 效果与旧项目完全一样；目前只做到“可运行 + 有旧模型 reference + 不误覆盖当前推荐”。

## 6. 回测概览

`python -m co_data_mingpan.cli backtest --game keno8 --window 40` 当前输出 `source_count=16`。

关键项:

| source | avg | ge5 | ge4 | min/max |
|---|---:|---:|---:|---:|
| archive_fusion_line | `3.925` | `13` | `23` | `1/7` |
| archive_data_line | `3.6` | `9` | `22` | `1/6` |
| archive_mingpan_line | `3.375` | `6` | `17` | `1/6` |
| residual_attention_line | `3.75` | `9` | `21` | `1/8` |
| residual_attention_reference | `3.6` | `10` | `20` | `0/7` |

解读:

- 主推融合线仍以旧三线 archive 为准，`avg/ge5/ge4` 当前最高。
- native residual 平均命中不差，但 ge5 事件数低于 archive fusion，不应替代三线主推。

## 7. Skill 迁移

已新增项目内 skill:

- `.codex/skills/lottery-mingpan-analysis/SKILL.md`
- `.codex/skills/lottery-mingpan-analysis/references/data-map.md`
- `.codex/skills/lottery-mingpan-analysis/references/analysis-workflow.md`
- `.codex/skills/lottery-mingpan-analysis/references/book-index.md`
- `.codex/skills/lottery-mingpan-analysis/references/theory-rules.md`
- `.codex/skills/lottery-mingpan-analysis/agents/openai.yaml`

适配内容:

- 旧 `dataset/` 路径改为新仓 `data/` 路径。
- 旧 `run_integrated_keno8_pipeline.py` 等入口改为新 CLI。
- root batch 入口收口为 `keno8.bat` 和 `run_integrated_keno8.bat`。
- 明确三线 archive 是当前主报告对齐源。
- 明确 residual 旧 20 源是 reference，不是当前 native 复刻。
- 移除旧仓大量 broad experiment 默认运行说明。

## 7.1 设计与接口文档

已新增长期维护文档:

- `docs/architecture_design.md`: 总体架构、数据流、SourceSet、三线、残差和严格性规则。
- `docs/module_reference.md`: 每个模块的职责、修改入口和测试覆盖。
- `docs/entrypoints_and_interfaces.md`: bat/CLI/script/config/JSON 接口说明。

入口收口:

- 保留 `keno8.bat`: 统一 dispatcher。
- 保留 `run_integrated_keno8.bat`: 常用一键集成兼容入口。
- 删除旧的单命令 bat 薄壳，改用 `keno8.bat <command>` 或 `python -m co_data_mingpan.cli <command> --game keno8`。

## 8. 当前未完成或有差异的点

这些不是运行失败，但属于迁移边界:

1. 三线内部 native 复刻未完成

当前新仓通过 `archive_three_line_report` 保持旧主推效果。旧仓内部的 `mingpan12_data_line_fusion` 生成逻辑还没有完整迁成新仓 native 模块。

2. 旧 integrated report 的参考实验区没有全部迁入

旧报告后半部分有大量参考实验，如 offset、cold50、router、backend optimizer、ledger router 等。新仓设计目标是不整包迁移这些脚本，目前只保留必要 archive/reference 和 focused 主流程。

4. codex-lottery 仍是数据来源，不是运行依赖

新仓不会直接运行 codex-lottery，但 `import-legacy` 会从配置路径复制 Stage2 JSON。后续若要彻底内部生成，需要再迁 codex Stage2 生成逻辑。

## 9. 效果判断

可以认为“主推三线效果”和原项目一样:

- 主推12码一致。
- 三线三组 pool12 一致。
- 三线验证指标一致。
- doctor 已检查 archive freshness，避免过期三线误用。

不能认为“所有实验效果”和原项目一样:

- residual 当前 native 模型不是旧 20 源模型。
- 旧 integrated report 里的大量参考策略没有全部迁移。
- 新仓 deliberately 收口，不运行旧几十条实验链。

## 10. 当前可提交状态

新仓当前适合提交到 GitHub:

- 代码和小 fixtures 可提交。
- `reports/local_inputs/`、完整 full chart、生成日报、缓存不提交。
- `.codex/skills/lottery-mingpan-analysis/` 可提交，作为新仓项目技能。
