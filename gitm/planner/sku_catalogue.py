"""Load datasheet peaks from ``catalogue.yaml`` for planner ``HardwareSpec``.

Uses datasheet fields only — never ``measured:`` (calibration ratios are for
reporting; wiring them into roofline ceilings would change residual floors and
lever ranking).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


def catalogue_path() -> Path:
    return Path(__file__).parent / "catalogue.yaml"


@lru_cache(maxsize=1)
def load_sku_rows() -> tuple[dict[str, Any], ...]:
    """Catalogue SKU rows, longest ``sku`` key first (GB200 before B200)."""
    raw = yaml.safe_load(catalogue_path().read_text()) or {}
    rows = list(raw.get("skus") or [])
    rows.sort(key=lambda r: len(str(r.get("sku") or "")), reverse=True)
    return tuple(rows)


def match_sku_row(sku: str | None) -> dict[str, Any] | None:
    """Best catalogue row whose ``sku`` is a substring of ``sku`` (case-insensitive)."""
    if not sku:
        return None
    needle = sku.lower()
    for row in load_sku_rows():
        key = str(row.get("sku") or "")
        if key and key.lower() in needle:
            return row
    return None


def datasheet_peaks(row: dict[str, Any]) -> dict[str, float | None]:
    """Datasheet peak fields from a catalogue row (ignores ``measured``)."""
    return {
        "peak_flops_fp16_per_s": row.get("peak_flops_fp16_per_s"),
        "peak_flops_fp8_per_s": row.get("peak_flops_fp8_per_s"),
        "peak_flops_fp4_per_s": row.get("peak_flops_fp4_per_s"),
        "peak_flops_fp32_per_s": row.get("peak_flops_fp32_per_s"),
        "hbm_bw_bytes_per_s": row.get("hbm_bw_bytes_per_s"),
        "hbm_capacity_bytes": row.get("hbm_capacity_bytes"),
        "interconnect_bw_bytes_per_s": row.get("interconnect_bw_bytes_per_s"),
        "arch": row.get("arch"),
    }
