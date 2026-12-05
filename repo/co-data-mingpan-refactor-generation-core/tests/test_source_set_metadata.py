from co_data_mingpan.sources.models import NumberSource
from co_data_mingpan.sources.source_set import attach_actual


def test_attach_actual_preserves_source_metadata() -> None:
    source = NumberSource.create(
        name="producer",
        family="native",
        period="2026001",
        ranked_numbers=[1, 2, 3],
        metadata={"producer_id": "native-v2", "config_hash": "abc"},
    )

    attached = attach_actual(source, {"2026001": frozenset({2, 5})})

    assert attached.actual_numbers == frozenset({2, 5})
    assert attached.metadata == source.metadata
