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
        core_key="hw.gpu.clock.sm",
        dcgm_id=100,
        nvml="nvmlDeviceGetClockInfo(NVML_CLOCK_SM)",
        shape="gauge",
        meaning="SM clock, MHz (DCGM_FI_DEV_SM_CLOCK)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="hw.gpu.throttle.reasons",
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
        meaning="a kernel was running, fraction 0-1 (DCGM percent x 0.01); not a saturation measure (DCGM_FI_DEV_GPU_UTIL)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="hw.power",
        dcgm_id=155,
        nvml="nvmlDeviceGetPowerUsage",
        shape="gauge",
        meaning="instantaneous draw, watts (DCGM_FI_DEV_POWER_USAGE)",
        hopper=True,
        blackwell=True,
        attributes={"hw.type": "gpu"},
    ),
    CounterMapping(
        core_key="hw.temperature",
        dcgm_id=150,
        nvml="nvmlDeviceGetTemperature(NVML_TEMPERATURE_GPU)",
        shape="gauge",
        meaning="die temperature, C (DCGM_FI_DEV_GPU_TEMP)",
        hopper=True,
        blackwell=True,
        attributes={"hw.type": "gpu", "hw.sensor_location": "die"},
    ),
    CounterMapping(
        core_key="hw.temperature",
        dcgm_id=140,
        nvml="nvmlDeviceGetTemperature(NVML_TEMPERATURE_MEMORY)",
        shape="gauge",
        meaning="HBM temperature, C (DCGM_FI_DEV_MEMORY_TEMP)",
        hopper=True,
        blackwell=True,
        attributes={"hw.type": "gpu", "hw.sensor_location": "memory"},
    ),
    CounterMapping(
        core_key="hw.errors",
        dcgm_id=311,
        nvml="nvmlDeviceGetTotalEccErrors(UNCORRECTED, VOLATILE)",
        shape="counter",
        meaning="volatile double-bit ECC errors (DCGM_FI_DEV_ECC_DBE_VOL_TOTAL)",
        hopper=True,
        blackwell=True,
        attributes={"hw.type": "gpu", "error.type": "ecc_volatile_dbe"},
    ),
    CounterMapping(
        core_key="hw.errors",
        dcgm_id=310,
        nvml="nvmlDeviceGetTotalEccErrors(CORRECTED, VOLATILE)",
        shape="counter",
        meaning="volatile single-bit ECC errors (DCGM_FI_DEV_ECC_SBE_VOL_TOTAL)",
        hopper=True,
        blackwell=True,
        attributes={"hw.type": "gpu", "error.type": "ecc_volatile_sbe"},
    ),
    CounterMapping(
        core_key="hw.gpu.throttle.time",
        dcgm_id=1420,
        nvml=None,
        shape="counter",
        meaning="ns throttled to stay under the power limit (DCGM_FI_DEV_CLOCKS_EVENT_REASON_SW_POWER_CAP_NS)",
        hopper=True,
        blackwell=True,
        attributes={"hw.gpu.throttle.reason": "sw_power_cap"},
    ),
    CounterMapping(
        core_key="hw.gpu.throttle.time",
        dcgm_id=1421,
        nvml=None,
        shape="counter",
        meaning="ns throttled for sync boost (..._SYNC_BOOST_NS)",
        hopper=True,
        blackwell=True,
        attributes={"hw.gpu.throttle.reason": "sync_boost"},
    ),
    CounterMapping(
        core_key="hw.gpu.throttle.time",
        dcgm_id=1422,
        nvml=None,
        shape="counter",
        meaning="ns of software thermal slowdown (..._SW_THERM_SLOWDOWN_NS)",
        hopper=True,
        blackwell=True,
        attributes={"hw.gpu.throttle.reason": "sw_thermal_slowdown"},
    ),
    CounterMapping(
        core_key="hw.gpu.throttle.time",
        dcgm_id=1423,
        nvml=None,
        shape="counter",
        meaning="ns of hardware thermal slowdown (..._HW_THERM_SLOWDOWN_NS)",
        hopper=True,
        blackwell=True,
        attributes={"hw.gpu.throttle.reason": "hw_thermal_slowdown"},
    ),
    CounterMapping(
        core_key="hw.gpu.throttle.time",
        dcgm_id=1424,
        nvml=None,
        shape="counter",
        meaning="ns of hardware power-brake slowdown (..._HW_POWER_BRAKE_SLOWDOWN_NS)",
        hopper=True,
        blackwell=True,
        attributes={"hw.gpu.throttle.reason": "hw_power_brake_slowdown"},
    ),
    CounterMapping(
        core_key="hw.gpu.graphics_engine.active",
        dcgm_id=1001,
        nvml=None,
        shape="gauge",
        meaning="fraction of time the graphics/compute engine was active (DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="hw.gpu.sm.active",
        dcgm_id=1002,
        nvml=None,
        shape="gauge",
        meaning="fraction of time at least one SM had a warp resident (DCGM_FI_PROF_SM_ACTIVE)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="hw.gpu.tensor_pipe.active",
        dcgm_id=1004,
        nvml=None,
        shape="gauge",
        meaning="fraction of time the tensor pipe was active (DCGM_FI_PROF_PIPE_TENSOR_ACTIVE)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="hw.gpu.dram.active",
        dcgm_id=1005,
        nvml=None,
        shape="gauge",
        meaning="fraction of time the DRAM interface was active (DCGM_FI_PROF_DRAM_ACTIVE)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="hw.gpu.nvlink.throughput",
        dcgm_id=1011,
        nvml=None,
        shape="gauge",
        meaning="NVLink tx summed over the GPU's links, bytes/s (DCGM_FI_PROF_NVLINK_TX_BYTES, GPU entity)",
        hopper=True,
        blackwell=True,
        attributes={"network.io.direction": "transmit"},
    ),
    CounterMapping(
        core_key="hw.gpu.nvlink.throughput",
        dcgm_id=1012,
        nvml=None,
        shape="gauge",
        meaning="NVLink rx summed over the GPU's links, bytes/s (DCGM_FI_PROF_NVLINK_RX_BYTES, GPU entity)",
        hopper=True,
        blackwell=True,
        attributes={"network.io.direction": "receive"},
    ),
    CounterMapping(
        core_key="hw.gpu.memory.usage",
        dcgm_id=252,
        nvml="nvmlDeviceGetMemoryInfo().used",
        shape="gauge",
        meaning="GPU memory (frame buffer) used, bytes (DCGM MiB x 1048576) (DCGM_FI_DEV_FB_USED)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="hw.gpu.xid.last",
        dcgm_id=230,
        nvml=None,  # NVML reports XIDs as events (nvmlEventTypeXidCriticalError), not a polled value
        shape="gauge",
        meaning="the last XID error code, not a count; 0 if none (DCGM_FI_DEV_XID_ERRORS)",
        hopper=True,
        blackwell=True,
    ),
    CounterMapping(
        core_key="hw.gpu.memory.row_remap",
        dcgm_id=393,
        nvml="nvmlDeviceGetRemappedRows (uncRows)",
        shape="counter",
        meaning="HBM rows remapped for uncorrectable errors (DCGM_FI_DEV_ROW_REMAP_UNCORRECTABLE)",
        hopper=True,
        blackwell=True,  # not checked on a Blackwell node
        attributes={"type": "uncorrectable"},
    ),
    CounterMapping(
        core_key="hw.gpu.memory.row_remap",
        dcgm_id=394,
        nvml="nvmlDeviceGetRemappedRows (corrRows)",
        shape="counter",
        meaning="HBM rows remapped for correctable errors (DCGM_FI_DEV_ROW_REMAP_CORRECTABLE)",
        hopper=True,
        blackwell=True,  # not checked on a Blackwell node
        attributes={"type": "correctable"},
    ),
    CounterMapping(
        core_key="hw.gpu.memory.row_remap.failed",
        dcgm_id=395,
        nvml="nvmlDeviceGetRemappedRows (failureOccurred)",
        shape="gauge",
        meaning="1 if a row remap failed: the GPU needs service (DCGM_FI_DEV_ROW_REMAP_FAILED)",
        hopper=True,
        blackwell=True,  # not checked on a Blackwell node
    ),
    CounterMapping(
        core_key="hw.gpu.memory.row_remap.pending",
        dcgm_id=396,
        nvml="nvmlDeviceGetRemappedRows (isPending)",
        shape="gauge",
        meaning="1 if a row remap waits for a GPU reset (DCGM_FI_DEV_ROW_REMAP_PENDING)",
        hopper=True,
        blackwell=True,  # not checked on a Blackwell node
    ),
    CounterMapping(
        core_key="hw.errors",
        dcgm_id=497,
        nvml="nvmlDeviceGetNvLinkErrorCounter (CRC, per link, summed)",
        shape="counter",
        meaning="NVLink CRC errors summed over the GPU's links (DCGM_FI_DEV_NVLINK_CRC_ERROR_TOTAL)",
        hopper=True,
        blackwell=False,  # NVLink 5 changed the error counters; unchecked without a Blackwell node
        attributes={"hw.type": "gpu", "error.type": "nvlink_crc"},
    ),
    CounterMapping(
        core_key="hw.errors",
        dcgm_id=1204,
        nvml=None,
        shape="counter",
        meaning="NVLink packets received malformed, summed over the GPU's links (DCGM_FI_DEV_NVLINK_RX_PACKET_MALFORMED_TOTAL); NVLink 5+ only",
        hopper=False,  # not supported on NVLink 4
        blackwell=True,  # declared by DCGM 4.7.1; not yet seen on hardware
        attributes={"hw.type": "gpu", "error.type": "nvlink_rx_malformed"},
    ),
    CounterMapping(
        core_key="hw.errors",
        dcgm_id=1214,
        nvml=None,
        shape="counter",
        meaning="NVLink received symbol errors, summed over the GPU's links (DCGM_FI_DEV_NVLINK_RX_SYMBOL_ERROR_TOTAL); NVLink 5+ only",
        hopper=False,  # not supported on NVLink 4
        blackwell=True,  # declared by DCGM 4.7.1; not yet seen on hardware
        attributes={"hw.type": "gpu", "error.type": "nvlink_rx_symbol"},
    ),
    CounterMapping(
        core_key="hw.errors",
        dcgm_id=1219,
        nvml=None,
        shape="counter",
        meaning="errors summed over each NVLink packet, summed over the GPU's links (DCGM_FI_DEV_NVLINK_EFFECTIVE_ERROR_TOTAL); NVLink 5+ only",
        hopper=False,  # not supported on NVLink 4
        blackwell=True,  # declared by DCGM 4.7.1; not yet seen on hardware
        attributes={"hw.type": "gpu", "error.type": "nvlink_effective"},
    ),
)


def mappings_missing_generation(generation: str) -> list[CounterMapping]:
    """Return entries that are not mapped for ``generation``."""
    if generation not in GENERATIONS:
        raise ValueError(f"unknown generation {generation!r}; expected one of {GENERATIONS}")
    return [m for m in COUNTER_MAP if not getattr(m, generation)]
