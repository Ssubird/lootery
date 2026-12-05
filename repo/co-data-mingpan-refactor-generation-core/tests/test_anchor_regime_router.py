from co_data_mingpan.experiments.anchor_regime_router import STRATEGIES, route


def _row(period: int, anchor_hits: int, band_hits: int) -> dict:
    return {
        "period": str(period),
        "anchor_hits": anchor_hits,
        "band_hits": band_hits,
        "anchors": [{"number": 10}, {"number": 20}],
    }


def test_router_uses_only_prior_rows() -> None:
    rows = {name: [_row(index, 0, 0) for index in range(8)] for name in STRATEGIES}
    rows["focused_logit_spread"][0] = _row(0, 2, 2)
    rows["focused_logit_spread"][1] = _row(1, 2, 2)
    rows["focused_logit_spread"][2] = _row(2, 2, 2)
    rows["focused_logit_spread"][3] = _row(3, 2, 2)
    rows["focused_logit_spread"][4] = _row(4, 0, 0)

    result = route(rows, lookback=4, warmup=4)

    assert result["rows"][0]["strategy"] == "focused_logit_spread"
    assert result["rows"][0]["anchor_hits"] == 0


def test_router_tie_is_deterministic() -> None:
    rows = {name: [_row(index, 1, 1) for index in range(8)] for name in STRATEGIES}
    result = route(rows, lookback=4, warmup=4)
    assert result["selected_counts"] == {"stage187_static_spread": 4}
