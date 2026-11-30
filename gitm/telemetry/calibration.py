"""Calibration record (ENG-106): derived ceiling against measured rate, per run.

    python -m gitm.telemetry.calibration rows FILE... | psql "$DATABASE_URL"

    python -m gitm.telemetry.calibration rows --ceilings MANIFEST record.json ...

FILE is a baseline ``record.json`` or a manifest (``deploy/collector/calibration/``).
A ceiling only attaches to a run with the same config hash, on the same chip and GPU
count: the config hash leaves the hardware out. Driver and runtime versions are not
matched, since a change in them is the drift the record is meant to show.

The hash is of the resolved config (:func:`resolve_config`): engine defaults filled
in and key spellings unified, so a config that leaves a default out and one that
sets it explicitly are the same config.

A ceiling is stored as derived, not recomputed from its compute and HBM parts. A
ceiling summed step by step (the larger of the two floors in each step, ENG-105)
is lower than either part's own ceiling, and its binding can be ``mixed``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PHASES = ("prefill", "decode", "combined")
BASES = ("step_span", "activity_union", "non_comm", "engine_decode", "engine_iteration",
         "collector_busy")
BINDINGS = ("compute", "hbm", "mixed", "tie")

#: Engine arguments that change the run but that a config may leave at their
#: defaults. A config is hashed with these filled in. vLLM's V1 engine, which
#: every config here runs, turns chunked prefill and prefix caching on by default.
ENGINE_DEFAULTS: dict[str, dict[str, Any]] = {
    "vllm": {"enable_chunked_prefill": True, "enable_prefix_caching": True,
             "scheduling_policy": "fcfs"},
}
#: Other spellings of a top-level config key, mapped to the one that is hashed.
KEY_ALIASES = {"hf_revision": "revision"}
#: Relative slack when checking that a combined ceiling is no higher than either part.
_CEILING_SLACK = 1e-9


def resolve_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """The config as the engine runs it: aliases unified and defaults filled in.

    An unknown engine is left as given. A key whose alias is also present must
    agree with it.
    """
    out: dict[str, Any] = {}
    for key, value in config.items():
        name = KEY_ALIASES.get(key, key)
        if name in out and out[name] != value:
            raise ValueError(f"config sets {name!r} twice, to {out[name]!r} and {value!r}")
        out[name] = value
    engine = str(out.setdefault("engine", "vllm"))
    defaults = ENGINE_DEFAULTS.get(engine)
    if defaults:
        out["engine_kwargs"] = defaults | dict(out.get("engine_kwargs") or {})
    return out


def config_hash(config: Mapping[str, Any]) -> str:
    resolved = resolve_config(config)
    return hashlib.sha256(json.dumps(resolved, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def vendor_of(chip: str) -> str:
    name = chip.lower()
    if "amd" in name or "instinct" in name or name.startswith("mi3"):
        return "amd"
    if "nvidia" in name or name.startswith(("h100", "h200", "b200")):
        return "nvidia"
    raise ValueError(f"can't tell the vendor of {chip!r}")


def _checked_ceiling(compute: float, hbm: float, ceiling: float | None,
                     binding: str | None, where: str) -> tuple[float, str]:
    """The ceiling and binding to store. Without an explicit ceiling it is the lower
    part, which is right only when every step binds on the same resource."""
    if ceiling is None:
        ceiling = min(compute, hbm)
        binding = binding or ("tie" if compute == hbm else "hbm" if hbm < compute else "compute")
    if binding not in BINDINGS:
        raise ValueError(f"{where}: binding must be one of {BINDINGS}, not {binding!r}")
    if ceiling <= 0 or ceiling > min(compute, hbm) * (1 + _CEILING_SLACK):
        raise ValueError(f"{where}: a ceiling of {ceiling} can't be above its compute ({compute}) "
                         f"or HBM ({hbm}) part")
    return float(ceiling), binding


@dataclass(frozen=True)
class Ceiling:
    """One phase's derived ceilings, valid only for the config and hardware they came from.

    ``ceiling_tok_s`` is the ceiling the residual is taken against, as derived; it
    is at most the lower of the two parts. ``binding`` is ``mixed`` when some
    steps bound on compute and others on HBM.
    """

    config_hash: str
    phase: str
    compute_tok_s: float
    hbm_tok_s: float
    method: str
    chip: str
    gpu_count: int
    ceiling_tok_s: float | None = None
    binding: str | None = None
    #: Absent until ENG-206 composes it; a single GPU has no interconnect to bind.
    interconnect_tok_s: float | None = None

    def __post_init__(self) -> None:
        ceiling, binding = _checked_ceiling(self.compute_tok_s, self.hbm_tok_s, self.ceiling_tok_s,
                                            self.binding, f"{self.phase} ceiling")
        object.__setattr__(self, "ceiling_tok_s", ceiling)
        object.__setattr__(self, "binding", binding)
        link = self.interconnect_tok_s
        if link is not None and not (math.isfinite(float(link)) and float(link) > 0):
            raise ValueError(f"{self.phase} ceiling: interconnect_tok_s must be a positive, finite "
                             f"rate, not {link!r}; omit it when no link rate is available")

    def fits(self, cfg_hash: str, phase: str, chip: str, gpu_count: int) -> bool:
        return (self.config_hash == cfg_hash and self.phase == phase
                and self.chip.strip().casefold() == chip.strip().casefold()
                and self.gpu_count == gpu_count)


@dataclass(frozen=True)
class CalibrationRow:
    run_id: str
    phase: str
    measured_basis: str
    measured_tok_s: float
    config_hash: str
    vendor: str
    chip: str
    gpu_count: int
    derived_compute_tok_s: float | None = None
    derived_hbm_tok_s: float | None = None
    derived_ceiling_tok_s: float | None = None
    binding: str | None = None
    ceiling_method: str | None = None
    driver_version: str | None = None
    runtime_version: str | None = None
    measured_at: str | None = None

    def __post_init__(self) -> None:
        if self.phase not in PHASES:
            raise ValueError(f"unknown phase {self.phase!r}")
        if self.measured_basis not in BASES:
            raise ValueError(f"unknown measured basis {self.measured_basis!r}")
        if self.measured_tok_s <= 0:
            raise ValueError(f"{self.run_id}: measured rate must be positive")
        parts = (self.derived_compute_tok_s, self.derived_hbm_tok_s, self.derived_ceiling_tok_s,
                 self.binding, self.ceiling_method)
        if any(p is None for p in parts) and any(p is not None for p in parts):
            raise ValueError(f"{self.run_id}: a ceiling needs its compute and HBM parts, "
                             "the ceiling itself, its binding and its method, or none of them")
        if self.derived_ceiling_tok_s is not None:
            _checked_ceiling(self.derived_compute_tok_s, self.derived_hbm_tok_s,
                             self.derived_ceiling_tok_s, self.binding, self.run_id)

    @property
    def residual(self) -> float | None:
        """measured / ceiling - 1, as the table computes it."""
        if self.derived_ceiling_tok_s is None:
            return None
        return self.measured_tok_s / self.derived_ceiling_tok_s - 1


def _ceiling_fields(c: Ceiling | None) -> dict[str, Any]:
    if c is None:
        return {}
    return {"derived_compute_tok_s": c.compute_tok_s, "derived_hbm_tok_s": c.hbm_tok_s,
            "derived_ceiling_tok_s": c.ceiling_tok_s, "binding": c.binding, "ceiling_method": c.method}


def find_ceiling(ceilings: Iterable[Ceiling], cfg_hash: str, phase: str, chip: str,
                  gpu_count: int) -> Ceiling | None:
    found = {c for c in ceilings if c.fits(cfg_hash, phase, chip, gpu_count)}
    if len(found) > 1:
        raise ValueError(f"two ceilings for {phase} on config {cfg_hash[:12]} ({gpu_count}x {chip})")
    return found.pop() if found else None


def rows_from_record(record: Mapping[str, Any], ceilings: Sequence[Ceiling] = (),
                     measured_at: str | None = None) -> list[CalibrationRow]:
    """One ``combined`` row for a usable baseline run record, none otherwise."""
    if record.get("state") != "baseline" or record.get("node_healthy_for_window") is False:
        return []
    gpu = record.get("gitm.gpu") or {}
    if not gpu.get("name") or not gpu.get("count"):
        raise ValueError(f"{record.get('run_id')}: the record has no GPU name or count")
    if (record.get("gitm.measurement") or {}).get("throughput_tok_s") is None:
        # The ENG-238 harness measures from the collector, not the engine's own count.
        raise ValueError(f"{record.get('run_id')}: the record has no gitm.measurement.throughput_tok_s"
                         + (" (measured_by: collector)" if record.get("measured_by") == "collector" else "")
                         + "; its rows come from its collector windows: python -m gitm.telemetry.gap "
                         "RECORD --ceilings MANIFEST --rows")
    cfg_hash = config_hash(record["baseline_config"])
    match = find_ceiling(ceilings, cfg_hash, "combined", gpu["name"], int(gpu["count"]))
    return [CalibrationRow(
        run_id=record["run_id"], phase="combined", measured_basis="engine_decode",
        measured_tok_s=float(record["gitm.measurement"]["throughput_tok_s"]),
        config_hash=cfg_hash, vendor=vendor_of(gpu["name"]), chip=gpu["name"],
        gpu_count=int(gpu["count"]), **_ceiling_fields(match),
        driver_version=record.get("driver_version"), runtime_version=record.get("cuda_version"),
        measured_at=measured_at,
    )]


def _phase_ceiling(manifest: Mapping[str, Any], run_id: str, phase: Mapping[str, Any],
                   cfg_hash: str) -> Ceiling | None:
    if "compute_tok_s" not in phase:
        return None
    method = manifest.get("ceiling_method")
    if not method:
        raise ValueError(f"{run_id}: a ceiling needs a ceiling_method")
    return Ceiling(cfg_hash, phase["phase"], float(phase["compute_tok_s"]), float(phase["hbm_tok_s"]),
                   method, manifest["chip"], int(manifest["gpu_count"]),
                   ceiling_tok_s=phase.get("ceiling_tok_s"), binding=phase.get("binding"),
                   interconnect_tok_s=phase.get("interconnect_tok_s"))


def rows_from_manifest(manifest: Mapping[str, Any], ceilings: Sequence[Ceiling] = ()) -> list[CalibrationRow]:
    """Rows for runs described by hand. A phase without a ceiling of its own takes a
    matching one from ``ceilings``, as a ``record.json`` run does."""
    cfg_hash = config_hash(manifest["config"])
    shared = {
        "config_hash": cfg_hash,
        "vendor": vendor_of(manifest["chip"]), "chip": manifest["chip"],
        "gpu_count": int(manifest["gpu_count"]),
        "driver_version": manifest.get("driver_version"),
        "runtime_version": manifest.get("runtime_version"),
    }
    rows = []
    for run in manifest["runs"]:
        for phase in run["phases"]:
            ceiling = _phase_ceiling(manifest, run["run_id"], phase, cfg_hash) or find_ceiling(
                ceilings, cfg_hash, phase["phase"], shared["chip"], shared["gpu_count"])
            rows += [CalibrationRow(
                run_id=run["run_id"], phase=phase["phase"], measured_basis=basis,
                measured_tok_s=float(rate), measured_at=run.get("measured_at"),
                **_ceiling_fields(ceiling), **shared,
            ) for basis, rate in phase["measured"].items()]
    return rows


def ceilings_from_manifest(manifest: Mapping[str, Any]) -> list[Ceiling]:
    """The ceilings a manifest derived, on its own config and hardware."""
    cfg_hash = config_hash(manifest["config"])
    found: dict[tuple[str, str], Ceiling] = {}
    for run in manifest["runs"]:
        for phase in run["phases"]:
            c = _phase_ceiling(manifest, run["run_id"], phase, cfg_hash)
            if c is not None and found.setdefault((cfg_hash, c.phase), c) != c:
                raise ValueError(f"{run['run_id']}: two different {c.phase} ceilings in one manifest")
    return list(found.values())


def _sql(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, int | float):
        return repr(value)
    return "'" + str(value).replace("'", "''") + "'"


def insert_sql(row: CalibrationRow) -> str:
    """An upsert, so reloading a run replaces its rows."""
    fields = asdict(row)
    keys = ("run_id", "phase", "measured_basis")
    updates = ", ".join(f"{k} = EXCLUDED.{k}" for k in fields if k not in keys)
    return (f"INSERT INTO calibration_records ({', '.join(fields)}) "
            f"VALUES ({', '.join(_sql(v) for v in fields.values())}) "
            f"ON CONFLICT ({', '.join(keys)}) DO UPDATE SET {updates};")


def rows_from_file(path: Path, ceilings: Sequence[Ceiling] = ()) -> list[CalibrationRow]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "runs" in data:
        return rows_from_manifest(data, ceilings)
    inputs = path.with_name("inputs.json")
    finished = json.loads(inputs.read_text(encoding="utf-8")).get("finished_at") if inputs.is_file() else None
    return rows_from_record(data, ceilings, measured_at=finished)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gitm.telemetry.calibration")
    sub = parser.add_subparsers(dest="command", required=True)
    rows = sub.add_parser("rows", help="print INSERTs for record.json or manifest files")
    rows.add_argument("files", nargs="+", type=Path)
    rows.add_argument("--ceilings", action="append", type=Path, default=[], metavar="MANIFEST",
                      help="attach this manifest's ceilings to matching runs that have none (repeatable)")
    args = parser.parse_args(argv)
    ceilings = [c for path in args.ceilings
                for c in ceilings_from_manifest(json.loads(path.read_text(encoding="utf-8")))]
    for path in args.files:
        try:
            found = rows_from_file(path, ceilings)
        except ValueError as e:
            print(f"calibration: {path}: {e}", file=sys.stderr)
            return 2
        for row in found:
            print(insert_sql(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
