from co_data_mingpan.models.lottery_gpt import (
    RET,
    SRC,
    NUMBER_COVARIATE_DIM,
    DRAW_PATCH_DIM,
    LotteryGPTConfig,
    STRUCTURAL_PROMPT_TOKEN_COUNT,
    build_gpt_dataset,
    draw_patch_prompt_matrix,
    encode_prompt,
    encode_training_sequence,
)
from co_data_mingpan.models.lottery_gpt_retrieval import current_retrieval_rankings, retrieval_rankings_by_period
from co_data_mingpan.models.lottery_gpt_native_sources import current_native_data_rankings, native_data_rankings_by_period
from co_data_mingpan.models.lottery_gpt_number_features import current_number_covariate_matrix
from co_data_mingpan.models.regime_features import RegimeRerankWeights, regime_rerank
from co_data_mingpan.models.in_context_table import InContextConfig, InContextSetPredictor, build_in_context_dataset
from tests.helpers import load_experiment_module


def test_source_tokens_extend_prompt_without_changing_default_prompt():
    default_prompt = encode_prompt([[1, 2, 3]])
    conditioned = encode_prompt([[1, 2, 3]], source_rankings=[range(1, 6)], source_top_k=5)
    assert SRC in conditioned
    assert len(conditioned) == len(default_prompt) + 7


def test_structural_tokens_extend_each_context_draw():
    default_prompt = encode_prompt([[1, 2, 3], [4, 5, 6]])
    conditioned = encode_prompt([[1, 2, 3], [4, 5, 6]], use_structural_tokens=True)
    assert len(conditioned) == len(default_prompt) + 2 * STRUCTURAL_PROMPT_TOKEN_COUNT


def test_build_gpt_dataset_supports_random_order_and_set_targets():
    rows = [{"period": str(i), "numbers": list(range(1, 21))} for i in range(8)]
    cfg = LotteryGPTConfig(context_draws=2, block_size=140, epochs=1, target_order="random", source_top_k=5)
    dataset = build_gpt_dataset(rows, cfg, source_rankings_by_period={"2": [tuple(range(1, 8))]})
    assert len(dataset) == 6
    assert dataset.set_targets.shape == (6, 80)
    assert dataset.set_targets[0].sum() == 20


def test_build_gpt_dataset_adds_retrieval_tokens():
    rows = [{"period": str(i), "numbers": list(range(i + 1, i + 21))} for i in range(12)]
    mapping = retrieval_rankings_by_period(rows, context_draws=2, retrieval_count=1, retrieval_top_k=5)
    cfg = LotteryGPTConfig(context_draws=2, block_size=160, epochs=1, retrieval_count=1, retrieval_top_k=5)
    dataset = build_gpt_dataset(rows, cfg, retrieval_rankings_by_period=mapping)
    assert RET in dataset.inputs[2].tolist()
    assert current_retrieval_rankings(rows, context_draws=2, retrieval_count=1, retrieval_top_k=5)


def test_native_data_rankings_cover_every_prior_period():
    rows = [{"period": str(i), "numbers": list(range(1, 21))} for i in range(5)]
    mapping = native_data_rankings_by_period(rows, ("short_frequency", "omission"), top_k=5)
    assert sorted(mapping) == ["1", "2", "3", "4"]
    assert len(mapping["4"]) == 2
    assert len(current_native_data_rankings(rows, ("repeat_neighbor",), top_k=5)[0]) == 5


def test_number_covariates_are_attached_to_dataset():
    rows = [{"period": str(i), "numbers": list(range(1, 21))} for i in range(8)]
    cfg = LotteryGPTConfig(context_draws=2, block_size=140, epochs=1, number_feature_dim=NUMBER_COVARIATE_DIM)
    dataset = build_gpt_dataset(rows, cfg)
    assert dataset.number_features.shape == (6, 80, NUMBER_COVARIATE_DIM)
    assert current_number_covariate_matrix(rows).shape == (80, NUMBER_COVARIATE_DIM)


def test_draw_patch_features_are_attached_to_draw_tokens():
    rows = [{"period": str(i), "numbers": list(range(1, 21))} for i in range(8)]
    cfg = LotteryGPTConfig(context_draws=2, block_size=160, epochs=1, draw_patch_dim=DRAW_PATCH_DIM)
    dataset = build_gpt_dataset(rows, cfg)
    assert dataset.draw_patch_features.shape == (6, 160, DRAW_PATCH_DIM)
    prompt = encode_prompt([tuple(range(1, 21)), tuple(range(2, 22))])
    matrix = draw_patch_prompt_matrix(prompt, [tuple(range(1, 21)), tuple(range(2, 22))], block_size=160)
    assert matrix.shape == (160, DRAW_PATCH_DIM)
    assert matrix.sum() > 0


def test_in_context_table_dataset_and_forward_shape():
    import torch

    rows = [{"period": str(i), "numbers": list(range(1, 21))} for i in range(80)]
    cfg = InContextConfig(support_size=4, min_history=12, d_model=32, n_heads=4, n_layers=1, dim_feedforward=64, epochs=1)
    dataset = build_in_context_dataset(rows, cfg)
    assert dataset.support_features.shape[1:] == (4, cfg.feature_dim)
    model = InContextSetPredictor(cfg)
    logits = model(
        torch.from_numpy(dataset.support_features[:2]),
        torch.from_numpy(dataset.support_labels[:2]),
        torch.from_numpy(dataset.query_features[:2]),
    )
    assert tuple(logits.shape) == (2, 80)


def test_regime_rerank_returns_full_ranking_and_diagnostics():
    history = [tuple(range(1, 21)), tuple(range(21, 41)), tuple(range(41, 61)), tuple(range(61, 81))]
    ranking, diagnostics = regime_rerank(
        tuple(range(1, 81)),
        history,
        source_rankings=[tuple(range(80, 60, -1))],
        weights=RegimeRerankWeights(source=0.5),
    )
    assert len(ranking) == 80
    assert sorted(ranking) == list(range(1, 81))
    assert "source_signal_mean" in diagnostics


def test_stage9_ensemble_rankings_are_complete_permutations():
    stage9 = load_experiment_module("stage9_gpt_in_context_ensemble")
    blended = stage9.weighted_ranking((1, 2, 3, 4), (4, 3, 2, 1), left_weight=0.75)
    merged = stage9.merge_front((5, 4, 3), (3, 2, 1), front_size=2)
    assert blended[:4] == (1, 2, 3, 4)
    assert len(blended) == 80
    assert sorted(blended) == list(range(1, 81))
    assert merged[:5] == (5, 4, 3, 2, 1)


def test_stage11_gate_grid_and_blend_rankings():
    stage11 = load_experiment_module("stage11_source_gate")
    grid = stage11.weight_grid(3, 0.5)
    blended = stage11.blend_rankings(((1, 2, 3), (3, 2, 1), (4, 5, 6)), (0.5, 0.25, 0.25))
    assert len(grid) == 6
    assert (1.0, 0.0, 0.0) in grid
    assert len(blended) == 80
    assert sorted(blended) == list(range(1, 81))
    assert blended[0] == 1


def test_stage12_period_features_and_dropout_shape():
    stage12 = load_experiment_module("stage12_learned_source_gate")
    from co_data_mingpan.evaluation.walk_forward import RankingEvent
    import torch

    events = [
        RankingEvent("1", "a", tuple(range(1, 81)), frozenset({1, 2, 3})),
        RankingEvent("1", "b", tuple(range(80, 0, -1)), frozenset({1, 2, 3})),
    ]
    features = stage12.period_features(events)
    dropped = stage12.FeatureDropout(2, 1.0, 123).apply(features)
    model = torch.nn.Linear(5, 1)
    ranking = stage12.build_current_ranking(
        model,
        type("Bundle", (), {"current_by_name": {"a": tuple(range(1, 81)), "b": tuple(range(80, 0, -1))}})(),
        ("a", "b"),
        "cpu",
    )
    assert features.shape == (80, 5)
    assert dropped.shape == features.shape
    assert dropped[:, :2].sum() == 0
    assert len(ranking) == 80
    assert sorted(ranking) == list(range(1, 81))


def test_stage13_consolidation_helpers_are_strict():
    stage13 = load_experiment_module("stage13_current_optimized_prediction")
    cuts = stage13.top_cuts((3, 1, 2, 4), cuts=(2, 4))
    metrics = stage13.metric_payload(
        {"gpt_data": {"top5": {"avg": 1.0}, "top8": {"avg": 2.0}, "top12": {"avg": 3.0}, "top20": {"avg": 4.0}}},
        "gpt_data",
    )
    assert cuts == {"top2": [3, 1], "top4": [3, 1, 2, 4]}
    assert metrics["top20"] == 4.0

    try:
        stage13.metric_payload({"gpt_data": {"top5": {}}}, "gpt_data")
    except (KeyError, TypeError):
        return
    raise AssertionError("missing metric fields must fail visibly")


def test_stage14_rank_portfolio_helpers_keep_full_permutations():
    stage14 = load_experiment_module("stage14_rank_portfolio")
    front = tuple(range(5, 0, -1))
    back = tuple(range(1, 81))
    merged = stage14.merge_front(front, back, 3)
    blended = stage14.blend_rankings((tuple(range(1, 81)), tuple(range(80, 0, -1))), (0.75, 0.25))
    assert merged[:5] == (5, 4, 3, 1, 2)
    assert len(merged) == 80
    assert sorted(merged) == list(range(1, 81))
    assert blended[0] == 1
    assert len(blended) == 80
    assert sorted(blended) == list(range(1, 81))


def test_stage15_near_miss_and_xuan5_theory_helpers():
    stage15 = load_experiment_module("stage15_noise_near_miss")
    expanded = stage15.neighbor_set((1, 10, 80))
    near = stage15.count_near_anchor_hits((10, 20, 30), frozenset({9, 20, 31}))
    theory = stage15.theoretical_xuan5(5)
    assert expanded == {1, 2, 9, 10, 11, 79, 80}
    assert near == 2
    assert theory["probabilities"]["hit5"] > 0
    assert theory["expected_roi"] < 0
