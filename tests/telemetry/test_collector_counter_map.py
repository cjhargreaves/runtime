"""Every collector counter is mapped on Hopper and Blackwell, except the listed exceptions."""

from __future__ import annotations

import json
from pathlib import Path

from gitm.telemetry.counter_map import COUNTER_MAP, GENERATIONS, mappings_missing_generation

# The collector's DCGM field table: the map must cover exactly its IDs.
_DCGM_FIELDS = Path(__file__).resolve().parents[2] / "collector" / "data" / "dcgm_fields.json"
_ENG83_DCGM_IDS = frozenset(f["id"] for f in json.loads(_DCGM_FIELDS.read_text())["fields"])

# Fields one generation lacks. NVLink 5 (Blackwell) has no CRC total (497); it splits link errors into
# malformed packets (1204), symbol errors (1214) and effective errors (1219), which NVLink 4 (Hopper) lacks.
_NOT_ON = {"blackwell": {497}, "hopper": {1204, 1214, 1219}}


def test_every_entry_mapped_on_hopper_and_blackwell():
    for gen in GENERATIONS:
        missing = {m.dcgm_id for m in mappings_missing_generation(gen)}
        assert missing == _NOT_ON.get(gen, set()), f"{gen} missing mappings: {sorted(missing)}"


def test_counter_map_covers_eng83_dcgm_field_ids():
    ids = {m.dcgm_id for m in COUNTER_MAP}
    assert ids == _ENG83_DCGM_IDS


def test_dcgm_ids_are_unique():
    ids = [m.dcgm_id for m in COUNTER_MAP]
    assert len(ids) == len(set(ids))


def test_shapes_are_gauge_or_counter():
    assert {m.shape for m in COUNTER_MAP} <= {"gauge", "counter"}
