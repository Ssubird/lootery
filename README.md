# lootery

彩票（双色球 / 快乐8）数据分析与预测研究仓库。代码、研究脚本、原始数据集中在这一个仓库里，统一走 `main` 分支开发。

## 目录结构

| 目录 | 内容 | 说明 |
| --- | --- | --- |
| `repo/co-data-mingpan-refactor-generation-core/` | 主工程（Python） | `src/` 是包源码，`tests/` 是测试，`webapp/` 是 FastAPI 服务，`docs/` 是 GitHub Pages 仪表盘，`scripts/` 是流水线脚本 |
| `work/` | 研究脚本与实验产物 | `k1`–`k6`、`m1`–`m2`、`g2` 等阶段脚本；`research_*/` 是每次研究的报告与结果 |
| `rawdata/` | 原始数据 | 双色球 / 快乐8 开奖序列、官方公告快照 |
| `优化方案_20261127.md` | 方案文档 | 阶段性优化思路 |

`work/.venv` 是唯一的虚拟环境（约 933 MB），`repo/.../.venv` 是指向它的软链接，两者都不入库。

## 快速开始

```powershell
# 激活虚拟环境
D:\lootery\work\.venv\Scripts\Activate.ps1

# 安装主工程（含 web 依赖）
cd D:\lootery\repo\co-data-mingpan-refactor-generation-core
pip install -e ".[web,dev]"

# 跑测试
pytest

# 启动 webapp
python -m uvicorn webapp.server:app --reload
```

## 开发约定

- **分支**：`main` 即开发主线，提交前先 `git pull --rebase`。
- **提交信息**：`type(scope): 摘要`，type 用 `feat` / `fix` / `docs` / `refactor` / `test` / `chore`。
- **测试**：改 `src/` 或 `webapp/` 后必须跑 `pytest`，失败不许提交。
- **大文件**：`.venv`、`*.npz`、`*.zip`、`*.log`、`reports/**`、`data/full|raw|interim|predict` 已在 `.gitignore` 中，禁止用 `git add -f` 强加。
- **AI 助手**：统一遵守 [`AGENTS.md`](AGENTS.md)。
