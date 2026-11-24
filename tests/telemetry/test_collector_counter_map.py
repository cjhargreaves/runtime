"""Every collector counter is mapped on Hopper and Blackwell."""

from __future__ import annotations

from gitm.telemetry.counter_map import COUNTER_MAP, GENERATIONS, mappings_missing_generation

# ENG-83 dcgm_fields.json IDs — fail if the map drifts.
_ENG83_DCGM_IDS = frozenset(
    {
        100,
        112,
        140,
        150,
        155,
        203,
        310,
        311,
        1001,
        1002,
        1004,
        1005,
        1011,
        1012,
        1420,
        1421,
        1422,
        1423,
        1424,
    }
)


def test_every_entry_mapped_on_hopper_and_blackwell():
    for gen in GENERATIONS:
        missing = mappings_missing_generation(gen)
        assert missing == [], f"{gen} missing mappings: {[m.core_key for m in missing]}"


def test_counter_map_covers_eng83_dcgm_field_ids():
    ids = {m.dcgm_id for m in COUNTER_MAP}
    assert ids == _ENG83_DCGM_IDS


def test_dcgm_ids_are_unique():
    ids = [m.dcgm_id for m in COUNTER_MAP]
    assert len(ids) == len(set(ids))


def test_shapes_are_gauge_or_counter():
    assert {m.shape for m in COUNTER_MAP} <= {"gauge", "counter"}
