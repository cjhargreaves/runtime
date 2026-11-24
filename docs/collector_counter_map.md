# Collector counter map (Hopper / Blackwell)

Dual-producer map: ENG-83 DCGM keys + NVML alternates + per-generation flags.
Code: [`gitm/telemetry/counter_map.py`](../gitm/telemetry/counter_map.py).

Every mapped field must exist on **hopper** and **blackwell**
(`tests/telemetry/test_collector_counter_map.py`). When ENG-83 merges, fold NVML and
generation flags into `collector/data/dcgm_fields.json` so this is not a second
vocabulary beside Pamela’s schema.
