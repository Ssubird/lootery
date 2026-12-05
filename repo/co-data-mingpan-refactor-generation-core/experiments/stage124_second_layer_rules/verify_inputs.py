"""Stage124 inputs.json 核验: 开奖号逐期比对 + 逐票命中数重算 (以 history 为准)."""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"F:/桌面/彩票预测/co-llm")
INPUTS_PATH = ROOT / "experiments/stage124_second_layer_rules/inputs.json"
HISTORY_PATH = ROOT / "data/raw/keno8_history.json"
OUT_PATH = ROOT / "experiments/stage124_second_layer_rules/verified_tickets.json"


def load_history_draws():
    rows = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    return {str(r["period"]): sorted(r["numbers"]) for r in rows}


def find_exact_period(nums, hist_draws):
    """在 history 中找与给定 20 个号完全一致的期号 (用于诊断 doc 期号标错)."""
    target = sorted(nums)
    return [p for p, h in hist_draws.items() if h == target]


def compare_draws(doc_draws, hist_draws):
    mismatches = []
    for period, doc_nums in doc_draws.items():
        hist_nums = hist_draws.get(period)
        if hist_nums is None:
            mismatches.append(f"period {period}: 缺失于 history")
            continue
        if sorted(doc_nums) != hist_nums:
            doc_only = sorted(set(doc_nums) - set(hist_nums))
            hist_only = sorted(set(hist_nums) - set(doc_nums))
            actual = find_exact_period(doc_nums, hist_draws)
            note = f"; doc 这组号实为 history 期 {actual} 的开奖" if actual else ""
            mismatches.append(
                f"period {period}: doc 多出 {doc_only}, history 多出 {hist_only}{note}"
            )
    return mismatches


def score_ticket(ticket, draw_set):
    return sum(1 for n in ticket if n in draw_set)


def collect_tickets(inputs, hist_draws):
    """统一展开四组票据为扁平记录, 命中数全部按 history 开奖重算."""
    records = []
    groups = [
        ("gpt_pick5_tickets", "gpt_pick5", None),
        ("gpt_6code_tickets", "gpt_6code", None),
        ("user_bought_tickets", "user", "user"),
        ("gpt_hindsight_full_hit_claims", "hindsight_claim", "hindsight"),
    ]
    for key, group, fixed_template in groups:
        for entry in inputs[key]:
            period = str(entry["period"])
            draw = hist_draws.get(period)
            if draw is None:
                raise KeyError(f"history 缺少期号 {period}, 无法计分")
            draw_set = set(draw)
            template = fixed_template or entry.get("template", group)
            tickets = entry["tickets"] if "tickets" in entry else [entry["ticket"]]
            for ticket in tickets:
                records.append({
                    "period": period,
                    "group": group,
                    "template": template,
                    "ticket": list(ticket),
                    "hits": score_ticket(ticket, draw_set),
                })
    return records


def main():
    inputs = json.loads(INPUTS_PATH.read_text(encoding="utf-8"))
    hist_draws = load_history_draws()

    mismatches = compare_draws(inputs["draws_claimed_in_doc"], hist_draws)
    records = collect_tickets(inputs, hist_draws)

    out = {
        "draws_match": not mismatches,
        "mismatches": mismatches,
        "scoring_basis": "data/raw/keno8_history.json (以 history 为准, 不信 doc)",
        "tickets": records,
    }
    OUT_PATH.write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"draws_match={out['draws_match']}")
    for m in mismatches:
        print(f"MISMATCH: {m}")
    print(f"total tickets={len(records)}")
    for r in records:
        print(f"{r['period']} {r['group']:16s} {r['template']:44s} "
              f"{r['ticket']} hits={r['hits']}")
    print(f"written: {OUT_PATH}")


if __name__ == "__main__":
    main()
