"""Smoke tests for active webapp routes.

Uses FastAPI TestClient. Heavy fixtures are mocked so this stays under 5 seconds.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from webapp.services.analysis_overview import _MainContext


@pytest.fixture()
def app_with_tmp_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    history = tmp_path / "keno8_history.json"
    history.write_text(
        json.dumps([
            {"period": "2026100", "numbers": list(range(1, 21))},
        ]),
        encoding="utf-8",
    )
    # Empty registry
    reg_dir = tmp_path / "reports" / "experiments"
    reg_dir.mkdir(parents=True)
    reg_path = reg_dir / "registry.json"
    reg_path.write_text(
        json.dumps({"schema_version": "1.0", "artifacts": [], "promoted_by_channel": {}}),
        encoding="utf-8",
    )

    import webapp.config as cfg
    monkeypatch.setattr(cfg, "RUNTIME_DIR", runtime)
    monkeypatch.setattr(cfg, "PREDICTIONS_LOG", runtime / "predictions.jsonl")
    monkeypatch.setattr(cfg, "USER_BETS_LOG", runtime / "user_bets.jsonl")
    monkeypatch.setattr(cfg, "MODEL_STATE", runtime / "model_state.json")
    monkeypatch.setattr(cfg, "USER_PREFS", runtime / "user_prefs.json")
    monkeypatch.setattr(cfg, "TASK_QUEUE_DIR", runtime / "task_queue")
    monkeypatch.setattr(cfg, "RUNS_DIR", runtime / "runs")
    monkeypatch.setattr(cfg, "HISTORY_PATH", history)

    from co_data_mingpan import registry as reg_mod
    monkeypatch.setattr(reg_mod, "REGISTRY_PATH", reg_path)

    # Reload service modules so they pick up new config paths
    for mod_name in [
        "webapp.services.bets_log",
        "webapp.services.prediction_log",
        "webapp.services.prediction_loader",
        "webapp.services.task_queue",
        "webapp.services.scheduler",
        "webapp.services.model_state",
        "webapp.services.base_model_freshness",
        "webapp.services.cold_number_overview",
        "webapp.services.analysis_overview",
        "webapp.routes.analysis",
        "webapp.routes.multi_lottery",
        "webapp.routes.predictions",
        "webapp.routes.bets",
        "webapp.routes.model",
        "webapp.routes.tasks",
        "webapp.routes.api",
        "webapp.server",
    ]:
        if mod_name in sys.modules:
            importlib.reload(sys.modules[mod_name])

    import webapp.server as server
    return server.app


def test_dashboard_returns_200(app_with_tmp_runtime) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app_with_tmp_runtime)
    res = client.get("/")
    assert res.status_code == 200
    assert "LotteryGPT" in res.text or "Dashboard" in res.text


def test_analysis_page_returns_200(app_with_tmp_runtime) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app_with_tmp_runtime)
    res = client.get("/analysis")
    assert res.status_code == 200
    assert "今日唯一方案" in res.text
    assert "复制今日方案" in res.text
    assert "研究证据" in res.text
    assert "辅助号码与当前证据" in res.text
    assert '<details class="material-regular depth-1 card analysis-evidence" open>' in res.text
    assert res.text.count("data-copy-ticket=") == 1
    assert "复制变形票6" not in res.text
    assert "复制影子6码" not in res.text
    assert "复制中心票" not in res.text
    assert "复制邻位票" not in res.text
    assert "Stage193 实战双票流程" not in res.text
    assert "Stage191 源头锚点" not in res.text
    assert "最新已开奖" in res.text
    assert "近5期走势" in res.text
    assert "每日开奖对账" in res.text
    assert "来源对照" in res.text
    assert "日报证据门控" in res.text
    assert "当前辅助推荐6（只读）" in res.text
    assert "随今日方案刷新，不替换上方生产方案" in res.text
    assert res.headers["cache-control"] == "no-store"
    assert "Cold50 候选" in res.text
    assert "杀号中心" in res.text
    assert "杀号外沿" in res.text
    assert res.text.count("辅助号码与当前证据") == 1
    assert "详细入口" in res.text
    assert "完整对账" in res.text
    assert "规则页" in res.text
    assert "Stage178 常规锚点" not in res.text
    assert "Stage182 用户锚点Gen2" not in res.text
    assert "Stage186 基模优选" not in res.text
    assert "统一对账输出" not in res.text
    assert "策略门控优化" not in res.text
    assert "Stage177 双票组合" not in res.text
    assert 'name="kind" value="analysis_one_click_refresh"' in res.text
    assert 'name="kind" value="analysis_research_refresh"' in res.text
    assert 'name="kind" value="analysis_refresh_with_model"' in res.text
    # The standalone derivative button is gone: the derivative refresh now always runs
    # inside the update chain, so a second button could only ever mean "run it twice".
    assert 'name="kind" value="refresh_mainline_derivatives"' not in res.text
    assert 'name="kind" value="stage178_anchor_refresh"' not in res.text
    assert 'name="kind" value="stage182_user_logic_refresh"' not in res.text
    assert 'name="kind" value="stage186_base_snapshot_ranker"' not in res.text
    assert (
        "analysis_one_click_refresh,analysis_refresh_with_model,analysis_research_refresh,"
        "forward_rule_refresh,full_refresh,refresh_mainline_derivatives"
    ) in res.text


def test_analysis_page_renders_live_cold50_without_shadow_report(
    app_with_tmp_runtime,
    monkeypatch,
) -> None:
    from fastapi.testclient import TestClient
    from webapp.services import analysis_overview

    monkeypatch.setattr(
        analysis_overview.cold_number_overview,
        "build",
        lambda: {
            "exists": True,
            "window": 50,
            "period_range": ["2026001", "2026050"],
            "items": [{"value": "68", "count": 7, "gap": 10}],
        },
    )

    html = TestClient(app_with_tmp_runtime).get("/analysis").text

    assert "68" in html
    assert "68：7 次 / 遗漏 10" in html
    assert "近 50 期" in html


def test_analysis_page_exposes_refresh_audit(
    app_with_tmp_runtime,
    monkeypatch,
) -> None:
    from fastapi.testclient import TestClient
    from webapp.services import analysis_overview

    monkeypatch.setattr(
        analysis_overview.refresh_audit,
        "build",
        lambda: {
            "exists": True,
            "state": "recomputed_same_numbers",
            "reason": "输入未变化，确定性模型重新计算后号码保持不变",
            "target_period": "2026228",
            "number_changed": False,
            "artifact_changed": True,
        },
    )

    response = TestClient(app_with_tmp_runtime).get("/analysis")

    assert response.status_code == 200
    assert "刷新审计" in response.text
    assert "确定性模型重新计算后号码保持不变" in response.text


def test_analysis_one_click_task_can_be_enqueued(app_with_tmp_runtime) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app_with_tmp_runtime)
    res = client.post(
        "/tasks/enqueue",
        data={"kind": "analysis_one_click_refresh"},
        follow_redirects=False,
    )
    assert res.status_code == 303
    assert res.headers["location"].startswith("/tasks/")


def test_analysis_research_task_can_be_enqueued(app_with_tmp_runtime) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app_with_tmp_runtime)
    res = client.post(
        "/tasks/enqueue",
        data={"kind": "analysis_research_refresh"},
        follow_redirects=False,
    )
    assert res.status_code == 303
    assert res.headers["location"].startswith("/tasks/")


def test_predictions_page_returns_200(app_with_tmp_runtime) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app_with_tmp_runtime)
    res = client.get("/predictions")
    assert res.status_code == 200


def test_bets_page_returns_200(app_with_tmp_runtime) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app_with_tmp_runtime)
    res = client.get("/bets")
    assert res.status_code == 200


def test_model_page_returns_200(app_with_tmp_runtime) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app_with_tmp_runtime)
    res = client.get("/model")
    assert res.status_code == 200


def test_multi_lottery_page_returns_200(app_with_tmp_runtime) -> None:
    """Only active-refresh reports and prediction logs are rendered."""
    from fastapi.testclient import TestClient
    client = TestClient(app_with_tmp_runtime)
    res = client.get("/multi_lottery")
    assert res.status_code == 200
    for name in ("双色球", "福彩3D", "七乐彩", "超级大乐透", "排列三", "排列五"):
        assert name in res.text, f"缺彩种 {name}"
    assert "长期期望为负" in res.text
    assert "无法由当前刷新流程重建的旧实验" in res.text
    assert "预测留痕" in res.text
    assert "Stage171" not in res.text


def test_multi_lottery_nav_link_present(app_with_tmp_runtime) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app_with_tmp_runtime)
    html = client.get("/").text
    assert 'href="/multi_lottery"' in html
    assert "其他彩种" in html


def test_analysis_nav_link_present(app_with_tmp_runtime) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app_with_tmp_runtime)
    html = client.get("/").text
    assert 'href="/analysis"' in html
    assert "快乐8分析" in html


def test_model_page_has_derivative_update_button(app_with_tmp_runtime) -> None:
    """The model page can enqueue derivative refit plus mainline refresh."""
    from fastapi.testclient import TestClient
    html = TestClient(app_with_tmp_runtime).get("/model").text
    assert 'name="kind" value="refresh_mainline_derivatives"' in html
    assert "立即更新派生产物并刷新主线" in html


def test_dashboard_visit_does_not_auto_enqueue(app_with_tmp_runtime) -> None:
    """回归：打开首页不再自动入队任何任务（用户 2026-05-31 报告的『一启动就自动刷新』）。"""
    import webapp.services.task_queue as tq
    from fastapi.testclient import TestClient
    TestClient(app_with_tmp_runtime).get("/")  # visit dashboard
    assert tq.list_tasks() == []  # 队列仍为空 —— 访问页面没有产生任何任务


def test_task_detail_shows_progress_bar(app_with_tmp_runtime) -> None:
    """运行中任务的详情页要渲染进度条（修复『点一键全更新后被甩到详情页、看不到进度条』）——
    progress.json 的 step/total 被画成百分比填充条 + 『第 N/总 步 · 标签』。"""
    import json
    from dataclasses import replace
    from pathlib import Path
    import webapp.config as cfg
    import webapp.services.task_queue as tq
    from fastapi.testclient import TestClient

    task = tq.enqueue("full_refresh")  # 真实 pending 任务，带 output_dir
    (cfg.TASK_QUEUE_DIR / "pending" / f"{task.task_id}.json").unlink()
    tq._write(replace(task, state="running", started_at="2026-05-31T00:00:00+00:00"), "running")
    Path(task.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(task.output_dir) / "progress.json").write_text(
        json.dumps({"step": 3, "total": 9, "label": "backbone 重训", "phase": "running"}),
        encoding="utf-8",
    )

    html = TestClient(app_with_tmp_runtime).get(f"/tasks/{task.task_id}/view").text
    assert "width:33%" in html      # 进度条填充宽度（3/9）
    assert "第 3/9 步" in html       # 步骤文字
    assert "backbone 重训" in html   # 当前步骤标签


def test_task_detail_no_progress_bar_when_pending(app_with_tmp_runtime) -> None:
    """pending（worker 还没接单、无 progress.json）时不渲染进度条，只显示等待提示。"""
    import webapp.services.task_queue as tq
    from fastapi.testclient import TestClient
    task = tq.enqueue("full_refresh")
    html = TestClient(app_with_tmp_runtime).get(f"/tasks/{task.task_id}/view").text
    assert "transition:width" not in html  # 进度条填充条（其独有样式）未渲染
    assert "排队中" in html                  # 只显示等待 worker 提示


def test_forward_rule_update_enqueues_task(app_with_tmp_runtime) -> None:
    """强规则页一键更新必须异步入队并跳任务详情，不能同步卡住当前页面。"""
    import webapp.services.task_queue as tq
    from fastapi.testclient import TestClient

    client = TestClient(app_with_tmp_runtime)
    html = client.get("/forward_rule_pipeline").text
    assert 'name="kind" value="forward_rule_refresh"' in html
    assert "Stage162-166" in html
    assert "Stage175/176/177" not in html
    assert "data-copy-ticket=" not in html
    assert "ph-copy" not in html
    response = client.post("/forward_rule_pipeline/rolling_update", follow_redirects=False)

    assert response.status_code == 303
    assert "/tasks/" in response.headers["location"]
    assert tq.list_tasks(state="pending")[0].kind == "forward_rule_refresh"


def test_forward_rule_refresh_steps_have_no_inner_timeout() -> None:
    """内部 step 不再用 600 秒之类的硬截断，避免数据更新慢时被错误杀掉。"""
    from webapp.services import rolling_overfit_rule_overview

    steps = rolling_overfit_rule_overview.update_steps()
    assert {step.timeout_seconds for step in steps} == {None}
    assert [step.name for step in steps][-3:] == [
        "stage164_param_consensus",
        "stage165_recovery_gate",
        "stage166_neighbor_sixcode",
    ]
    assert all(Path(step.command[1]).is_file() for step in steps)


def test_forward_rule_refresh_steps_can_reuse_parent_data_update() -> None:
    """分析页一键链已先跑 full_refresh 时，规则刷新应显式跳过重复 data_update。"""
    from webapp.services import rolling_overfit_rule_overview

    steps = rolling_overfit_rule_overview.update_steps(include_data_update=False)
    assert steps[0].name == "stage140_refresh"
    assert "update_data" not in {step.name for step in steps}


def test_nav_contains_only_active_primary_routes(app_with_tmp_runtime) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app_with_tmp_runtime)
    html = client.get("/").text
    assert 'href="/analysis"' in html
    assert 'href="/multi_lottery"' in html
    assert 'href="/reconciliation"' in html
    assert 'href="/bets"' in html
    assert 'href="/forward_rule_pipeline"' in html
    assert 'href="/native"' not in html
    assert 'href="/purchase_strategy_synthesis"' not in html


def test_bets_submit_then_lists(app_with_tmp_runtime) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app_with_tmp_runtime)
    res = client.post(
        "/bets",
        data={
            "period": "2026100",
            "tickets": "01 02 03 04 05",
            "stake_per_ticket": "2.0",
            "purchase_time": "2026-05-20T09:00:00+00:00",
            "purchase_status": "accepted",
            "note": "smoke test",
        },
        follow_redirects=False,
    )
    assert res.status_code in (200, 303)
    res2 = client.get("/bets")
    assert "2026100" in res2.text


def test_api_decision_returns_json(app_with_tmp_runtime) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app_with_tmp_runtime)
    res = client.get("/api/decision")
    assert res.status_code == 200
    payload = res.json()
    assert "artifact" in payload
    assert "decision" in payload


def test_tasks_enqueue_data_update(app_with_tmp_runtime) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app_with_tmp_runtime)
    res = client.post("/tasks/enqueue", data={"kind": "data_update"}, follow_redirects=False)
    assert res.status_code in (200, 303)
    rows = client.get("/tasks").json()
    assert any(r["kind"] == "data_update" for r in rows)


def test_tasks_enqueue_rejects_unknown(app_with_tmp_runtime) -> None:
    from fastapi.testclient import TestClient
    client = TestClient(app_with_tmp_runtime)
    res = client.post("/tasks/enqueue", data={"kind": "bogus"})
    assert res.status_code == 400


def test_prediction_detail_renders_trailing_monitor(app_with_tmp_runtime, monkeypatch) -> None:
    from fastapi.testclient import TestClient
    import webapp.services.prediction_log as plog

    plog.append({
        "period": "2026128",
        "decision_time": "2026-05-20T09:00:00+00:00",
        "abstain": False,
        "abstain_reason": None,
        "main": {"ticket": [1, 2, 3, 4, 5], "verifier_score": 1.0, "source_layer": "stage40"},
        "exploration": [],
        "diagnostics": {
            "candidate_pool_size": 10,
            "verifier_top1_score": 0.85,
            "verifier_score_distribution_median": 0.50,
            "stage37_calibration_state": "winner_keep",
            "portfolio_avg_shared_numbers": 0.0,
            "trailing_K50_hit4plus_rate": 0.18,
        },
        "__artifact_id": "test-artifact",
        "__run_id": "test-run",
    })

    client = TestClient(app_with_tmp_runtime)
    res = client.get("/predictions/2026128")
    assert res.status_code == 200
    assert "trailing K=50 hit4+ rate" in res.text
    assert "0.1800" in res.text
    assert "monitor-only" in res.text


def hero_context(status: str, completed: int = 0) -> "_MainContext":
    from webapp.services.analysis_overview import _MainContext

    return _MainContext(
        target_period="2026001",
        hero_evidence={
            "status": status,
            "forward_periods_completed": completed,
            "forward_periods_required": 120,
            "failed_checks": [] if status == "promoted" else ["forward_min_periods"],
            "unattributed_periods": [],
        },
    )


def test_analysis_main5_does_not_bypass_production_abstain() -> None:
    from webapp.services.analysis_overview import _main5

    stage40 = {
        "abstain": True,
        "period": "2026001",
        "target_period": "2026001",
        "main": {"ticket": [10, 20, 30, 40, 50]},
    }
    stage193 = {
        "exists": True,
        "seed_ticket": [1, 2, 3, 4, 5, 6],
        "seed_copy_text": "01 02 03 04 05 06",
        "evidence_status": "promoted",
        "ticket_mode": "ticket_output_enabled",
        "scope": {"current_target_period": "2026001"},
    }

    main = _main5(stage40, stage193, hero_context("promoted"))

    assert main["status"] == "当前主推"
    assert main["copy_text"] == "10 20 30 40 50"


def test_analysis_main5_badge_reports_the_gate_verdict_not_production() -> None:
    """A hero short of forward evidence must not claim production on the badge."""
    from webapp.services.analysis_overview import _main5

    stage40 = {
        "period": "2026001",
        "target_period": "2026001",
        "main": {"ticket": [10, 20, 30, 40, 50]},
    }

    main = _main5(stage40, {}, hero_context("shadow", completed=7))

    assert main["evidence_status"] == "shadow"
    assert "shadow" in main["status"]
    assert "7/120" in main["status"]
    assert "当前主推" not in main["status"]


def test_analysis_main5_keeps_production_when_stage193_is_shadow() -> None:
    from webapp.services.analysis_overview import _main5

    stage40 = {
        "period": "2026001",
        "target_period": "2026001",
        "main": {"ticket": [10, 20, 30, 40, 50]},
    }
    stage193 = {
        "exists": True,
        "seed_ticket": [1, 2, 3, 4, 5, 6],
        "evidence_status": "shadow",
        "ticket_mode": "observation_only",
        "scope": {"current_target_period": "2026001"},
    }

    main = _main5(stage40, stage193, hero_context("shadow"))

    assert main["copy_text"] == "10 20 30 40 50"
    assert main["source_layer"] == ""


def test_ssq_detail_page_returns_200(app_with_tmp_runtime) -> None:
    from fastapi.testclient import TestClient

    client = TestClient(app_with_tmp_runtime)
    res = client.get("/multi_lottery/ssq")
    assert res.status_code == 200
    assert "双色球" in res.text
    assert "预测留痕和开奖对账" in res.text
    assert "Stage171" not in res.text


def test_lottery_detail_pages_return_200(app_with_tmp_runtime) -> None:
    from fastapi.testclient import TestClient

    client = TestClient(app_with_tmp_runtime)
    for path in ("/multi_lottery/3d", "/multi_lottery/sh15x5"):
        res = client.get(path)
        assert res.status_code == 200
        assert "当前刷新流程生成的回测" in res.text
