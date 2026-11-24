"""H200 ceilings from catalogue datasheet must match pre-strip context.py values.

Norm-4 pass: zero hardcoded H200 peaks in context fallbacks; derived HardwareSpec
equals the historical inventory numbers. Lever ranges stay relative grids (not
SKU-derived absolutes) — assert those grids are unchanged.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from gitm.planner.context import (
    _FALLBACK_PEAKS,
    _FALLBACK_QUANT,
    hardware_spec_for,
    peak_for_sku,
)

# Pre-strip H200 inventory (docs/sku_constant_inventory.md / former context.py).
_H200_PRE_STRIP = {
    "peak_flops_fp16_per_s": 989e12,
    "peak_flops_bf16_per_s": 989e12,
    "peak_flops_fp8_per_s": 1979e12,
    "peak_flops_fp4_per_s": 0.0,
    "peak_flops_fp32_per_s": 67e12,
    "peak_mem_bw_bytes_per_s": 4800e9,
    "interconnect_bw_bytes_per_s": 900e9,
    "arch": "hopper",
    "memory_bytes": 141e9,
}


def test_h200_not_in_fallback_tables():
    assert "H200" not in _FALLBACK_PEAKS
    assert "H200" not in _FALLBACK_QUANT


def test_h200_hardware_spec_matches_pre_strip():
    hw = hardware_spec_for(peak_for_sku("NVIDIA H200"))
    assert hw is not None
    for field, expected in _H200_PRE_STRIP.items():
        got = getattr(hw, field)
        assert got == expected, f"{field}: {got!r} != {expected!r}"


def test_h200_nvml_style_name_matches():
    hw = hardware_spec_for(peak_for_sku("NVIDIA H200"))
    assert hw.peak_flops_fp16_per_s == 989e12
    assert peak_for_sku("H200").peak_bw_bytes_s == 4800e9


def test_a100_pcie_keeps_fallback_not_sxm_catalogue():
    """Catalogue A100 is SXM4-80GB → A100-SXM; PCIe names must not get 80 GB / 2.039 TB/s."""
    pcie = hardware_spec_for(peak_for_sku("NVIDIA A100-PCIE-40GB"))
    assert pcie.memory_bytes == 40e9
    assert pcie.peak_mem_bw_bytes_per_s == 1555e9
    sxm = hardware_spec_for(peak_for_sku("NVIDIA A100-SXM4-80GB"))
    assert sxm.memory_bytes == 80e9
    assert sxm.peak_mem_bw_bytes_per_s == 2039e9


def test_l40s_uses_catalogue_not_l40_fallback():
    """L40S is its own catalogue row; must not silently inherit L40 (181 TF, no link)."""
    l40 = hardware_spec_for(peak_for_sku("NVIDIA L40"))
    l40s = hardware_spec_for(peak_for_sku("NVIDIA L40S"))
    assert l40.peak_flops_fp16_per_s == 181e12
    assert l40.interconnect_bw_bytes_per_s == 0.0  # unpriced collectives
    assert l40s.peak_flops_fp16_per_s == 3.6205e14
    assert l40s.peak_mem_bw_bytes_per_s == 8.64e11
    assert l40s.interconnect_bw_bytes_per_s == 6.4e10  # PCIe Gen4 x16
    assert l40s.memory_bytes == 4.8e10


def test_lever_ranges_remain_relative_not_h200_absolute():
    """Pre-strip had no H200 numeric max-batch/KV/TP grids — relative only."""
    lib = yaml.safe_load((Path("gitm/kernels/library.yaml")).read_text())
    by_name = {e["name"]: e for e in lib["interventions"]}
    # Relative multiplier grids (identity with historical library.yaml).
    assert by_name["max_num_seqs_dynamic"]["value_multiplier_grid"] == [0.5, 2.0, 4.0]
    assert by_name["gpu_memory_utilization_dynamic"]["value_multiplier_grid"] == [
        0.95,
        1.03,
        1.10,
    ]
    # TP/PP stay fixed value=2 allowlists, not capacity-derived.
    assert by_name["tensor_parallel_size_2"]["value"] == 2
    assert by_name["pipeline_parallel_size_2"]["value"] == 2
    assert "H200" in by_name["tensor_parallel_size_2"]["applicability"]["requires_hardware"]
