"""中英术语字典 + Jinja 友好工具。

页面上所有出现的英文术语都集中在 TERMS 里：
  - zh:    简短中文标签（前端显示）
  - en:    英文原文（保留在 ⓘ 浮窗里）
  - desc:  一句话解释（≤ 40 字，照顾非技术用户）

通过 webapp/services/i18n.term(key) 返回 dict，
配合 templates 中的 `{{ term('verifier_score') | tcn }}` 之类的宏使用。
"""
from __future__ import annotations

from typing import Dict


TERMS: Dict[str, Dict[str, str]] = {
    # ─── 核心字段 ──────────────────────────────────────────
    "main": {"zh": "主推", "en": "main", "desc": "stage40 portfolio 选出的当期 1 张主推票"},
    "exploration": {"zh": "探索票", "en": "exploration", "desc": "为了多样性挑出的 4 张备选票"},
    "abstain": {"zh": "弃投", "en": "abstain", "desc": "校准门未通过，模型建议本期不下注"},
    "ticket": {"zh": "号票", "en": "ticket", "desc": "一组 5 个号码组成的彩票"},
    "candidate_pool": {"zh": "候选池", "en": "candidate pool", "desc": "Stage39 当期挖出的所有候选票（≈ 95 张）"},
    "pool12": {"zh": "12 球候选池", "en": "pool12", "desc": "每条主线给出的 12 球候选池"},
    "pick5": {"zh": "5 球精选", "en": "pick5", "desc": "从 12 球候选池里挑出的 5 球主推"},

    # ─── 验证器 / 投资组合 ────────────────────────────────
    "verifier_score": {"zh": "验证器评分", "en": "verifier_score", "desc": "HGBT 验证器给候选票的打分；≥0.85 强 / 0.5-0.85 中 / ≤0.5 弱"},
    "verifier_top1": {"zh": "首位评分", "en": "verifier top1 score", "desc": "10 张候选里最高的验证器评分"},
    "verifier_median": {"zh": "评分中位数", "en": "verifier score median", "desc": "10 张候选评分的中位数，越高代表整体越稳"},
    "portfolio_shared_numbers": {"zh": "组合共号数", "en": "portfolio avg shared numbers", "desc": "主+探索票两两共享的号码数均值；越小则\"至少中一注\"的概率越高，生产门控 <=1"},
    "trailing_K50": {"zh": "近 50 期命中率", "en": "trailing K=50 hit4+ rate", "desc": "⚠ 仅监控，Stage44 已 OOS 证伪（p>0.24），不可参与决策"},

    # ─── 命中 / 收益 ─────────────────────────────────────
    "hit5": {"zh": "5 中", "en": "hit5", "desc": "5 号全中，单张概率 1/1551 约 0.06%"},
    "hit4plus": {"zh": "4 中及以上", "en": "hit4+", "desc": "至少命中 4 个号码（payout ≥ ¥500）"},
    "hit3": {"zh": "3 中", "en": "hit3", "desc": "恰好命中 3 个号码（payout ¥25）"},
    "miss": {"zh": "未中", "en": "miss", "desc": "命中 < 3 个号码（无 payout）"},
    "roi": {"zh": "回报率", "en": "ROI", "desc": "净盈亏 / 总投入；负数代表亏损"},
    "roi_no5": {"zh": "去 hit5 回报率", "en": "ROI no5", "desc": "剔除 hit5 大奖后的 ROI，更稳健"},
    "net_profit": {"zh": "净盈亏", "en": "net profit", "desc": "payout 减 stake"},
    "payout": {"zh": "派彩", "en": "payout", "desc": "按命中数兑付的金额"},
    "stake": {"zh": "投注", "en": "stake", "desc": "本次买票的总花费"},

    # ─── 三条主线 ────────────────────────────────────────
    "mingpan_line": {"zh": "命盘线", "en": "mingpan_line", "desc": "基于 iztro 命盘四柱 + 12 主星的推荐"},
    "data_line": {"zh": "数据线", "en": "data_line", "desc": "基于 neighborhood kernel 与 main_state 的推荐"},
    "fusion_line": {"zh": "融合线", "en": "fusion_line", "desc": "命盘 0.5 + 数据 0.5 + main_state 1.5 的融合推荐"},
    "ge3": {"zh": "≥3", "en": "ge3", "desc": "命中 3 球及以上的期数"},
    "ge4": {"zh": "≥4", "en": "ge4", "desc": "命中 4 球及以上的期数"},
    "ge5": {"zh": "全中", "en": "ge5", "desc": "5 球全中的期数（=hit5）"},
    "validation": {"zh": "验证窗口", "en": "validation 40", "desc": "最近 40 期验证窗口"},
    "calibration": {"zh": "校准窗口", "en": "calibration 60", "desc": "最近 60 期校准窗口"},

    # ─── 校准 / Conformal Gate ────────────────────────────
    "ece": {"zh": "校准误差", "en": "ECE", "desc": "Expected Calibration Error；阈值 0.05，越小越好"},
    "ece_train": {"zh": "训练校准误差", "en": "train ECE", "desc": "训练集 ECE"},
    "ece_holdout": {"zh": "保留集校准误差", "en": "holdout ECE", "desc": "保留集 ECE，超阈值会触发弃投"},
    "ticket_mode_active": {"zh": "正常下注", "en": "active", "desc": "校准通过，可以正常下注"},
    "ticket_mode_obs": {"zh": "仅观察", "en": "observation-only", "desc": "校准未通过，建议只看不买"},
    "threshold": {"zh": "阈值", "en": "threshold", "desc": "判定是否通过的临界值"},

    # ─── Regime 检测 ──────────────────────────────────────
    "regime": {"zh": "市场态", "en": "regime", "desc": "Stage27 检测当期处于哪种规律阶段"},
    "regime_confidence": {"zh": "态势置信度", "en": "confidence", "desc": "Regime 检测的可信度 0-1"},
    "regime_selected": {"zh": "推荐策略", "en": "selected policy", "desc": "当前 regime 下推荐的 policy"},
    "regime_explore": {"zh": "探索策略", "en": "exploration policy", "desc": "当前 regime 下额外探索的 policy"},

    # ─── Cadence / 节奏 ──────────────────────────────────
    "cadence": {"zh": "节奏指标", "en": "cadence", "desc": "Stage36 滚动 5 期 hit4+ 命中节奏"},
    "block5_lb": {"zh": "5 期块下界", "en": "block5 Wilson 95% LB", "desc": "5 期一块计算命中率的 95% 置信下界；≥0.18 健康"},
    "wilson_lb": {"zh": "下界 LB", "en": "lower bound", "desc": "Wilson 95% 置信下界"},
    "wilson_ub": {"zh": "上界 UB", "en": "upper bound", "desc": "Wilson 95% 置信上界"},
    "mean": {"zh": "均值", "en": "mean", "desc": "样本均值"},
    "drought": {"zh": "干旱期", "en": "drought", "desc": "最近连续未 hit4+ 的期数"},
    "rolling5": {"zh": "5 期滚动", "en": "rolling5", "desc": "5 期滚动成功率"},
    "random_baseline": {"zh": "随机基线", "en": "random baseline", "desc": "10 张随机票的理论命中率，作为对比基准"},

    # ─── 候选 source layer 标签 ──────────────────────────
    "source_layer": {"zh": "来源", "en": "source_layer", "desc": "候选票来自哪一种挖掘策略"},
    "src_baseline": {"zh": "基线", "en": "baseline", "desc": "Backbone 原始 top 票"},
    "src_top_prob": {"zh": "高概率", "en": "top_prob", "desc": "概率最高的票（按 backbone 排）"},
    "src_residual_aug": {"zh": "残差增强", "en": "residual_aug", "desc": "Stage35 残差信号增强后的票"},
    "src_source_gate": {"zh": "源信号门", "en": "source_gate", "desc": "Stage11 源信号 gate 选出的票"},
    "src_hub_anchored": {"zh": "热门锚定", "en": "hub_anchored", "desc": "围绕历史 hub 号码组装的票"},
    "src_cadence": {"zh": "节奏选票", "en": "cadence", "desc": "Stage36 cadence 选出的票"},
    "src_pair_lift": {"zh": "对子相伴", "en": "pair_lift", "desc": "Stage38 对子相伴选出的票"},

    # ─── Pattern mining ─────────────────────────────────
    "pattern_mining": {"zh": "模式挖掘", "en": "Pattern Mining", "desc": "Stage38 在 1949 期上挖号码 pair/triple 相关性"},
    "top_hubs": {"zh": "热门号", "en": "top hubs", "desc": "出现热对子最多的 10 个号码"},
    "hot_pair_count": {"zh": "热对子数", "en": "hot pair count", "desc": "该号参与的热对子数量"},
    "pair_lift": {"zh": "对子提升", "en": "pair lift", "desc": "对子相伴概率 / 期望概率"},
    "triple_lift": {"zh": "三元提升", "en": "triple lift", "desc": "三元相伴概率 / 期望概率"},
    "forensic_falsified": {"zh": "已 OOS 证伪", "en": "falsified (OOS audit)", "desc": "在样本外审计中已证伪，仅作研究产物"},

    # ─── Stage 状态 ──────────────────────────────────────
    "promoted": {"zh": "已上线", "en": "promoted", "desc": "正在 production 使用"},
    "shadow": {"zh": "影子候选", "en": "shadow", "desc": "paper-trade 中，未上线，等待 5 项 gate 通过"},
    "research": {"zh": "研究中", "en": "research", "desc": "实验阶段，不参与决策"},
    "falsified": {"zh": "已证伪", "en": "falsified", "desc": "严格回测已否决，不可再用"},
    "deprecated": {"zh": "已废弃", "en": "deprecated", "desc": "历史方案，已被替代"},
    "monitor_only": {"zh": "仅监控", "en": "monitor-only", "desc": "不参与决策的观察字段"},

    # ─── 4-tier 训练 ─────────────────────────────────────
    "tier_T1": {"zh": "T1 实时推理", "en": "T1 inference", "desc": "每期触发，秒级"},
    "tier_T2": {"zh": "T2 验证器训练", "en": "T2 verifier refit", "desc": "每天，分钟级"},
    "tier_T3": {"zh": "T3 主干 audit", "en": "T3 backbone audit", "desc": "每月，仅审计不动模型"},

    # ─── Shadow promotion gate ──────────────────────────
    "gate_periods": {"zh": "影子运行期数", "en": "min_shadow_periods", "desc": "≥20 期 paper-trade"},
    "gate_block5": {"zh": "5 期块下界", "en": "block5_wilson_lb", "desc": "≥0.18"},
    "gate_roi": {"zh": "去 hit5 回报", "en": "roi_no5", "desc": "≥ -0.10"},
    "gate_dd": {"zh": "最大回撤", "en": "drawdown_roi", "desc": "≤ 0.35"},
    "gate_pvalue": {"zh": "p 值显著性", "en": "stage26_adj_p", "desc": "≥ 0.10（不被随机置乱否决）"},

    # ─── Policy 名字 ──────────────────────────────────────
    "policy": {"zh": "策略", "en": "policy", "desc": "一种从候选池挑票的方法"},
    "policy_raw_top5": {"zh": "原始 top5", "en": "raw_top5", "desc": "直接取 backbone 概率前 5"},
    "policy_top3_fill2": {"zh": "top3 补 2", "en": "top3_fill2", "desc": "取 top3 + 再填 2 张邻近票"},
    "policy_consensus": {"zh": "共识选票", "en": "consensus_ticket", "desc": "多 backbone 共识投票"},
    "policy_hit4_stable": {"zh": "稳态 hit4", "en": "hit4_stable", "desc": "针对 hit4+ 稳态优化"},

    # ─── Stage 编号 ────────────────────────────────────────
    "stage27": {"zh": "Stage27 市场态检测", "en": "Stage27 regime detector v2", "desc": "front_raw_shift / top3_shift / jaccard"},
    "stage29": {"zh": "Stage29 健康度", "en": "Stage29 set health", "desc": "entropy / turnover / p_ge4"},
    "stage36": {"zh": "Stage36 节奏", "en": "Stage36 rolling hit4+ cadence", "desc": "block5 Wilson 95% LB 节奏指标"},
    "stage37": {"zh": "Stage37 校准门", "en": "Stage37 calibration conformal gate", "desc": "ECE 校准 + 弃投决策"},
    "stage38": {"zh": "Stage38 模式挖掘", "en": "Stage38 pattern mining", "desc": "pair / triple / hub 挖掘（仅研究）"},
    "stage39": {"zh": "Stage39 验证器", "en": "Stage39 expanded ticket verifier", "desc": "40 维特征 HGBT 验证器"},
    "stage40": {"zh": "Stage40 组合优化", "en": "Stage40 portfolio optimizer", "desc": "5 张主+探索 + 两注共号<=1 发散 gate（当前主策略）"},
    "stage41": {"zh": "Stage41 验证器 v4", "en": "Stage41 verifier v4 embargo", "desc": "shadow 中"},
    "stage44": {"zh": "Stage44 短期反转", "en": "Stage44 short-term reversion", "desc": "已证伪：12 种变体 paired bootstrap p>0.24"},

    # ─── Set Health 指标 ───────────────────────────────────
    "entropy": {"zh": "熵", "en": "entropy", "desc": "候选号码分散度，越高越分散"},
    "turnover": {"zh": "换手率", "en": "turnover", "desc": "相邻期候选变化幅度"},
    "p_ge4": {"zh": "≥4 概率", "en": "p_ge4", "desc": "策略预测 hit4+ 的命中率"},

    # ─── G1 forensic ──────────────────────────────────────
    "hit10": {"zh": "10 中", "en": "hit10", "desc": "10 张候选里至少一张 hit5"},
    "lift_vs_expected": {"zh": "提升倍数", "en": "lift vs expected", "desc": "实测 hit10 / 期望 hit10；>1.0 算有信号"},
    "expected_pair_rate": {"zh": "对子期望概率", "en": "expected pair rate", "desc": "随机假设下的对子相伴概率"},
    "expected_triple_rate": {"zh": "三元期望概率", "en": "expected triple rate", "desc": "随机假设下的三元相伴概率"},

    # ─── 任务 / 系统 ───────────────────────────────────────
    "task_data_update": {"zh": "刷新开奖与三线", "en": "data_update", "desc": "legacy 三线 current 快刷新 + 拉最新开奖 + 重建 daily/残差/回测"},
    "task_predict": {"zh": "触发新预测", "en": "predict", "desc": "运行 Stage40 portfolio 预测，写入 data/runtime/runs/"},
    "task_retrain_verifier": {"zh": "重训验证器", "en": "retrain_verifier", "desc": "重新训练 ticket verifier，注册为影子候选（不自动上线）"},
    "task_init_registry": {"zh": "初始化注册表", "en": "init_registry", "desc": "首次运行时建立实验产物注册表"},
    "task_state_pending": {"zh": "排队中", "en": "pending", "desc": "任务已入队，等待执行"},
    "task_state_running": {"zh": "运行中", "en": "running", "desc": "任务执行中"},
    "task_state_success": {"zh": "已完成", "en": "success", "desc": "任务成功结束"},
    "task_state_failed": {"zh": "失败", "en": "failed", "desc": "任务非零退出"},
    "task_state_timeout": {"zh": "超时", "en": "timeout", "desc": "任务超时被终止"},
    "purchase_accepted": {"zh": "实际成交", "en": "accepted", "desc": "彩票站受理；计入花费与结算"},
    "purchase_rejected": {"zh": "平台拒单", "en": "rejected_by_platform", "desc": "未受理；不计花费"},
    "purchase_not_bought": {"zh": "未购买", "en": "not_bought", "desc": "仅作记录，不计花费"},

    # ─── Artifact / 通用 ──────────────────────────────────
    "artifact": {"zh": "实验产物", "en": "artifact", "desc": "一次实验生成的报告/模型版本号"},
    "artifact_id": {"zh": "产物编号", "en": "artifact_id", "desc": "实验产物唯一编号"},
    "channel": {"zh": "频道", "en": "channel", "desc": "产物所属的发布通道"},
    "stage": {"zh": "阶段", "en": "stage", "desc": "实验阶段编号"},
    "status": {"zh": "状态", "en": "status", "desc": "当前状态"},
    "period": {"zh": "期号", "en": "period", "desc": "彩票期号"},
    "last60": {"zh": "近 60 期", "en": "last60", "desc": "最近 60 期窗口"},
    "last120": {"zh": "近 120 期", "en": "last120", "desc": "最近 120 期窗口"},
    "last240": {"zh": "近 240 期", "en": "last240", "desc": "最近 240 期窗口"},
}


def term(key: str) -> Dict[str, str]:
    """返回指定术语的 zh/en/desc 字典；找不到则回退到 key 自身。"""
    if key in TERMS:
        return TERMS[key]
    return {"zh": key, "en": key, "desc": ""}


def tcn(key: str) -> str:
    """快捷：只取中文。"""
    return term(key).get("zh", key)


def ttip(key: str) -> str:
    """快捷：生成 tooltip 文本 'English · 解释'。"""
    t = term(key)
    en = t.get("en", "")
    desc = t.get("desc", "")
    if en and desc:
        return f"{en} · {desc}"
    return en or desc or ""
