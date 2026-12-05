# AGENTS.md — 本仓库的 AI 开发约定

所有 AI 助手（Antigravity / Gemini / Codex / Claude Code / Cursor）在本仓库工作时必须遵守以下规则。

## 1. 改动范围

- 业务代码只在 `repo/co-data-mingpan-refactor-generation-core/` 内改，不要动 `work/` 里的历史研究产物。
- `rawdata/` 是原始数据，**只读**，不要修改、重命名或删除。
- `_local_backup/` 是本地备份（含迁移前的旧 `.git`），**不要读取、不要提交**。
- `work/.venv` 是共享虚拟环境，不要删除、不要重建，也不要 `pip install` 到全局 Python。

## 2. 提交

- 提交信息格式：`type(scope): 摘要`，type ∈ `feat` `fix` `docs` `refactor` `test` `chore`。
- 一次提交只做一件事，不要把格式化、重构、新功能混在一起。
- 提交前在 `repo/co-data-mingpan-refactor-generation-core/` 下运行 `pytest`，全绿才允许提交。

## 3. 禁止入库的内容

`.gitignore` 已覆盖以下内容，**禁止使用 `git add -f` 绕过**：

- `.venv/`、`__pycache__/`、`*.pyc`
- `*.npz`、`*.zip`、`*.log`
- `reports/**`、`data/full|raw|interim|predict|runtime/**`
- `experiments/**/*.{json,jsonl,md,html}`（除 `experiments/README.md`）

新增数据文件前先确认大小：单个文件超过 10 MB 就先问人，不要直接提交。

## 4. 代码风格

- Python 目标版本 `>=3.11`，遵循 `pyproject.toml` 的依赖约束。
- 不改动与本任务无关的文件，不做顺手格式化。
- 新增模块放在 `src/co_data_mingpan/`，配套测试放 `tests/`，保持现有命名风格。

## 5. 报告与结论

- 涉及数据结论的改动，必须在 `work/research_*/` 或 `docs/` 留下可复现的说明。
- 不要宣称未经测试验证的效果；实验数据与代码不一致时，以代码和测试为准。
