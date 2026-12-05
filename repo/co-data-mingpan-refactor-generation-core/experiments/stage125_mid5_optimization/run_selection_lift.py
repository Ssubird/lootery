"""Stage125 entrypoint: run all methods, dual null, dump JSON."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).parent))

import core  # noqa: E402
from methods import METHODS, PICK  # noqa: E402

BONFERRONI_THRESHOLD = core.ALPHA / core.BONFERRONI_TESTS


def _metric_block(count, n, p_theory, null_mean, null_var, null_samples):
    return {
        "count": count,
        "expected": round(n * p_theory, 4),
        "z_theory": round(core.z_theory(count, n, p_theory), 4),
        "z_empirical": round(core.z_empirical(count, null_mean, null_var), 4),
        "p_mc": round(core.p_two_sided_empirical(count, null_samples), 6),
    }


def run() -> dict:
    draws_rows = core.load_chronological()
    draws = [list(r["numbers"]) for r in draws_rows]
    periods_index = {str(r["period"]): i for i, r in enumerate(draws_rows)}

    print(f"history periods={len(draws)} warmup={core.WARMUP_PERIODS}", flush=True)
    null = core.build_empirical_null(draws)
    print(
        f"empirical null over {core.NULL_REPLAYS} replays: "
        f"mid5 mean={null['mid5_mean']:.3f} var={null['mid5_var']:.3f} "
        f"mid4+ mean={null['mid4_mean']:.3f} var={null['mid4_var']:.3f}",
        flush=True,
    )

    methods_out = []
    for name, fn in METHODS.items():
        rng = random.Random(core.METHOD_SEED)
        n, mid5, mid4 = core.run_method(fn, draws, rng)
        m5 = _metric_block(mid5, n, core.P_MID5, null["mid5_mean"], null["mid5_var"], null["mid5_samples"])
        m4 = _metric_block(mid4, n, core.P_MID4PLUS, null["mid4_mean"], null["mid4_var"], null["mid4_samples"])
        methods_out.append(_assemble(name, n, m5, m4))
        print(f"{name}: n={n} mid5={mid5}(exp {m5['expected']}) mid4+={mid4}(exp {m4['expected']}) z5={m5['z_empirical']} z4={m4['z_empirical']}", flush=True)

    methods_out.append(_stage52_block(draws, periods_index, null))

    findings = _findings(methods_out)
    verdict = _verdict(methods_out)
    payload = {
        "stage": "stage125_mid5_optimization",
        "history_periods_total": len(draws),
        "warmup_periods": core.WARMUP_PERIODS,
        "p_mid5_theory": core.P_MID5,
        "p_mid4plus_theory": core.P_MID4PLUS,
        "null_replays": core.NULL_REPLAYS,
        "null_n_periods": null["n_periods"],
        "null_mid5_mean": round(null["mid5_mean"], 4),
        "null_mid5_var": round(null["mid5_var"], 4),
        "null_mid4plus_mean": round(null["mid4_mean"], 4),
        "null_mid4plus_var": round(null["mid4_var"], 4),
        "bonferroni_tests": core.BONFERRONI_TESTS,
        "bonferroni_threshold": BONFERRONI_THRESHOLD,
        "methods": methods_out,
        "findings": findings,
        "verdict": verdict,
    }
    core.OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written -> {core.OUTPUT_PATH}", flush=True)
    return payload


def _assemble(name, n, m5, m4):
    return {
        "name": name,
        "n_periods": n,
        "mid5": m5,
        "mid4plus": m4,
        "passes_bonferroni": (m5["p_mc"] < BONFERRONI_THRESHOLD or m4["p_mc"] < BONFERRONI_THRESHOLD),
    }


def _stage52_block(draws, periods_index, null):
    n, mid5, mid4, used, target_draws = core.load_stage52(periods_index, draws)
    if n == 0:
        return {"name": "stage52_main", "n_periods": 0, "skipped": True,
                "note": "no archived stage52 main tickets matched history"}
    sn = core.small_n_null(target_draws)
    m5 = _metric_block(mid5, n, core.P_MID5, sn["mid5_mean"], sn["mid5_var"], sn["mid5_samples"])
    m4 = _metric_block(mid4, n, core.P_MID4PLUS, sn["mid4_mean"], sn["mid4_var"], sn["mid4_samples"])
    block = _assemble("stage52_main", n, m5, m4)
    block["periods_used"] = used
    block["note"] = (
        "small sample (only 18 archived stage52 forward periods); null is a "
        "dedicated same-pipeline replay against these exact draws, correctly scaled"
    )
    return block


def _findings(methods_out):
    findings = []
    for m in methods_out:
        if m.get("skipped"):
            findings.append({
                "name": m["name"], "z": 0.0, "p": 1.0, "direction": "null",
                "summary": m.get("note", "skipped"),
            })
            continue
        # report the more extreme of the two metrics for the headline finding
        cand = max((m["mid5"], "mid5"), (m["mid4plus"], "mid4plus"), key=lambda c: abs(c[0]["z_empirical"]))
        block, metric = cand
        z = block["z_empirical"]
        p = block["p_mc"]
        direction = "positive" if z > 0 else ("negative" if z < 0 else "null")
        if abs(z) < 2:
            direction = "null"
        findings.append({
            "name": f"{m['name']}::{metric}",
            "z": round(z, 4),
            "p": round(p, 6),
            "direction": direction,
            "summary": (
                f"{m['name']} {metric} count={block['count']} vs expected "
                f"{block['expected']} (z_emp={z}, z_theory={block['z_theory']}, "
                f"p_mc={p}); bonferroni={'PASS' if p < BONFERRONI_THRESHOLD else 'FAIL'}"
            ),
        })
    return findings


def _verdict(methods_out):
    winners = [m["name"] for m in methods_out
               if not m.get("skipped") and m.get("passes_bonferroni")]
    if winners:
        return (f"选号方法可提高中5/中4+率: {','.join(winners)} 过 Bonferroni; "
                "需 forward 复核")
    return ("没有任何选号方法能让 keno8 '选5中5' 或 '中4+' 频率超随机 2σ "
            "(全史预注册回测, 14 检验 Bonferroni 全 FAIL); 快乐8 严格 iid, "
            "规则选号不提高命中率")


if __name__ == "__main__":
    run()
