"""Hopper / Blackwell counter map.

Keys and DCGM IDs match ENG-83 ``collector/data/dcgm_fields.json``. NVML is the
alternate producer. Every entry must be mapped for both generations.
"""

from __future__ import annotations

from dataclasses import dataclass

GENERATIONS = ("hopper", "blackwell")


@dataclass(frozen=True)
class CounterMapping:
    core_key: str
    dcgm_id: int
    nvml: str | None  # None = DCGM-only
    shape: str  # "gauge" | "counter"
    meaning: str
    hopper: bool
    blackwell: bool
    attributes: dict[str, str] | None = None


COUNTER_MAP: tuple[CounterMapping, ...] = (
    CounterMapping(
        core_key="nvidia.sm_clock",
        dcgm_id=100,
        nvml="nvmlDeviceGetClockInfo(NVML_CLOCK_SM)",
        shape="gauge",
        meaning="SM clock, MHz (DCGM_FI_DEV_SM_CLOCK)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="nvidia.throttle_reasons",
        dcgm_id=112,
        nvml="nvmlDeviceGetCurrentClocksThrottleReasons",
        shape="gauge",
        meaning="throttle reason bitmask, un-normalized (DCGM_FI_DEV_CLOCKS_EVENT_REASONS)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="hw.gpu.utilization",
        dcgm_id=203,
        nvml="nvmlDeviceGetUtilizationRates().gpu",
        shape="gauge",
        meaning="a kernel was running, percent; not a saturation measure (DCGM_FI_DEV_GPU_UTIL)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="hw.gpu.power",
        dcgm_id=155,
        nvml="nvmlDeviceGetPowerUsage",
        shape="gauge",
        meaning="instantaneous draw, watts (DCGM_FI_DEV_POWER_USAGE)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="hw.gpu.temperature",
        dcgm_id=150,
        nvml="nvmlDeviceGetTemperature(NVML_TEMPERATURE_GPU)",
        shape="gauge",
        meaning="die temperature, C (DCGM_FI_DEV_GPU_TEMP)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="nvidia.hbm_temperature",
        dcgm_id=140,
        nvml="nvmlDeviceGetTemperature(NVML_TEMPERATURE_MEMORY)",
        shape="gauge",
        meaning="HBM temperature, C (DCGM_FI_DEV_MEMORY_TEMP)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="nvidia.ecc_volatile_dbe",
        dcgm_id=311,
        nvml="nvmlDeviceGetTotalEccErrors(UNCORRECTED, VOLATILE)",
        shape="counter",
        meaning="volatile double-bit ECC errors (DCGM_FI_DEV_ECC_DBE_VOL_TOTAL)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="nvidia.ecc_volatile_sbe",
        dcgm_id=310,
        nvml="nvmlDeviceGetTotalEccErrors(CORRECTED, VOLATILE)",
        shape="counter",
        meaning="volatile single-bit ECC errors (DCGM_FI_DEV_ECC_SBE_VOL_TOTAL)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="nvidia.throttle_time",
        dcgm_id=1420,
        nvml=None,
        shape="counter",
        meaning="ns throttled to stay under the power limit (DCGM_FI_DEV_CLOCKS_EVENT_REASON_SW_POWER_CAP_NS)",
        hopper=True,
        blackwell=True,
        attributes={"reason": "sw_power_cap"},
    ),
    CounterMapping(
        core_key="nvidia.throttle_time",
        dcgm_id=1421,
        nvml=None,
        shape="counter",
        meaning="ns throttled for sync boost (..._SYNC_BOOST_NS)",
        hopper=True,
        blackwell=True,
        attributes={"reason": "sync_boost"},
    ),
    CounterMapping(
        core_key="nvidia.throttle_time",
        dcgm_id=1422,
        nvml=None,
        shape="counter",
        meaning="ns of software thermal slowdown (..._SW_THERM_SLOWDOWN_NS)",
        hopper=True,
        blackwell=True,
        attributes={"reason": "sw_thermal_slowdown"},
    ),
    CounterMapping(
        core_key="nvidia.throttle_time",
        dcgm_id=1423,
        nvml=None,
        shape="counter",
        meaning="ns of hardware thermal slowdown (..._HW_THERM_SLOWDOWN_NS)",
        hopper=True,
        blackwell=True,
        attributes={"reason": "hw_thermal_slowdown"},
    ),
    CounterMapping(
        core_key="nvidia.throttle_time",
        dcgm_id=1424,
        nvml=None,
        shape="counter",
        meaning="ns of hardware power-brake slowdown (..._HW_POWER_BRAKE_SLOWDOWN_NS)",
        hopper=True,
        blackwell=True,
        attributes={"reason": "hw_power_brake_slowdown"},
    ),
    CounterMapping(
        core_key="nvidia.gr_engine_active",
        dcgm_id=1001,
        nvml=None,
        shape="gauge",
        meaning="fraction of time the graphics/compute engine was active (DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="nvidia.sm_active",
        dcgm_id=1002,
        nvml=None,
        shape="gauge",
        meaning="fraction of time at least one SM had a warp resident (DCGM_FI_PROF_SM_ACTIVE)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="nvidia.tensor_pipe_active",
        dcgm_id=1004,
        nvml=None,
        shape="gauge",
        meaning="fraction of time the tensor pipe was active (DCGM_FI_PROF_PIPE_TENSOR_ACTIVE)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="nvidia.dram_active",
        dcgm_id=1005,
        nvml=None,
        shape="gauge",
        meaning="fraction of time the DRAM interface was active (DCGM_FI_PROF_DRAM_ACTIVE)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="nvidia.nvlink.tx_bytes_per_s",
        dcgm_id=1011,
        nvml=None,
        shape="gauge",
        meaning="NVLink tx summed over the GPU's links, bytes/s (DCGM_FI_PROF_NVLINK_TX_BYTES, GPU entity)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="nvidia.nvlink.rx_bytes_per_s",
        dcgm_id=1012,
        nvml=None,
        shape="gauge",
        meaning="NVLink rx summed over the GPU's links, bytes/s (DCGM_FI_PROF_NVLINK_RX_BYTES, GPU entity)",
        hopper=True,
        blackwell=True,
    ),
)


def mappings_missing_generation(generation: str) -> list[CounterMapping]:
    """Return entries that are not mapped for ``generation``."""
    if generation not in GENERATIONS:
        raise ValueError(f"unknown generation {generation!r}; expected one of {GENERATIONS}")
    return [m for m in COUNTER_MAP if not getattr(m, generation)]
