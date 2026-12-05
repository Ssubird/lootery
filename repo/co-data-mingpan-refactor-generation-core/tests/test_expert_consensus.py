from co_data_mingpan.sources.expert_consensus import SOURCE_NAME, build_expert_consensus_sources
from co_data_mingpan.sources.models import NumberSource


def test_expert_consensus_builds_current_and_history() -> None:
    current = (
        NumberSource.create(name="a", family="x", period="3", ranked_numbers=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
        NumberSource.create(name="b", family="x", period="3", ranked_numbers=[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]),
    )
    historical = (
        NumberSource.create(name="a", family="x", period="1", ranked_numbers=current[0].ranked_numbers, actual_numbers=frozenset({1, 2})),
        NumberSource.create(name="b", family="x", period="1", ranked_numbers=current[1].ranked_numbers, actual_numbers=frozenset({1, 2})),
    )

    current_source, historical_sources = build_expert_consensus_sources(current_sources=current, historical_sources=historical)

    assert current_source is not None
    assert current_source.name == SOURCE_NAME
    assert current_source.top(3) == (2, 3, 4)
    assert historical_sources[0].actual_numbers == frozenset({1, 2})
