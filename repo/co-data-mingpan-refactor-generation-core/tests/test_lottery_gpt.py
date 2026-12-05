from co_data_mingpan.models.lottery_gpt import (
    DRAW,
    EOS,
    VOCAB_SIZE,
    LotteryGPT,
    LotteryGPTConfig,
    build_gpt_dataset,
    encode_prompt,
    encode_training_sequence,
    number_to_token,
    prefix_hit_counts,
    token_to_number,
)


def test_lottery_gpt_token_roundtrip_and_prompt_shape():
    assert token_to_number(number_to_token(80)) == 80
    cfg = LotteryGPTConfig(context_draws=2, block_size=100, epochs=1)
    assert number_to_token(80) < cfg.vocab_size
    prompt = encode_prompt([[1, 2, 3], [4, 5, 6]])
    assert prompt[0] == 1
    assert prompt[-1] == DRAW
    sequence = encode_training_sequence([[1, 2, 3], [4, 5, 6]], [7, 8, 9])
    assert sequence[-1] == EOS


def test_build_gpt_dataset_uses_contiguous_context():
    rows = [
        {"period": str(i), "numbers": list(range(1, 21))}
        for i in range(10)
    ]
    cfg = LotteryGPTConfig(context_draws=3, block_size=100, epochs=1)
    dataset = build_gpt_dataset(rows, cfg)
    assert len(dataset) == 7
    assert dataset.periods[0] == "3"
    assert dataset.prompt_lengths[0] == 1 + 3 * 22 + 1


def test_prefix_hit_counts_follow_generated_order():
    hits = prefix_hit_counts([10, 20, 30, 40, 50], [20, 40, 60], cuts=(2, 5))
    assert hits == {"2": 1, "5": 2}


def test_lottery_gpt_moe_forward_shape():
    import torch

    cfg = LotteryGPTConfig(
        context_draws=2,
        block_size=100,
        epochs=1,
        d_model=32,
        n_heads=4,
        n_layers=2,
        dim_feedforward=64,
        ffn_type="moe",
        moe_num_experts=4,
        moe_top_k=2,
    )
    model = LotteryGPT(cfg)
    logits = model(torch.ones((2, 20), dtype=torch.long))
    assert tuple(logits.shape) == (2, 20, VOCAB_SIZE)
