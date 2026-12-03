"""SGLang launched with any server argument, by SGLang's own argument names.

:class:`~gitm.engines.sglang.SGLangKind` takes three levers under vLLM's names. The knob
table (ENG-231) has about 40 SGLang flags, so the restart search launches through this kind:
a config is ``{"max_running_requests": 256, "enable_mixed_chunk": True}``, each key a
``sglang.launch_server`` argument.

SGLang changes some arguments on its own after it parses them, with at most a log line:
n-gram speculation turns mixed chunk off, for example. An engine whose config says mixed
chunk while the server runs without it would credit a gain to a setting that wasn't on, so
every launch is checked against the server's ``/server_info``, and one that didn't take an
argument fails with both values named.

SGLang also sizes some unset arguments from others: the memory fraction from the prefill
chunk and CUDA-graph sizes, the graph size from the running-request cap, and that cap to 48
under speculation. A launched engine's config therefore also holds what the server sized, so
the next launch, built from it, changes only what it names, and a kept setting is never reset.
"""

from __future__ import annotations

import json
import math
import urllib.error
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, fields
from typing import Any

from gitm.engines.interface import Engine, Knob, LaunchError
from gitm.engines.sglang import SGLangEngine, SGLangKind, _get_json

__all__ = ["SGLangArgsKind", "not_taken", "server_info", "sized_by_server"]

#: Arguments the kind sets itself.
_OWNED = ("model_path", "revision", "port")
#: An alias SGLang resolves before it reports.
_ALIASES = {"speculative_algorithm": {"NEXTN": "EAGLE"}}
#: Under attention DP the server reports these per rank or rescaled.
_SPLIT_BY_ATTN_DP = ("chunked_prefill_size", "schedule_conservativeness")
#: The switches SGLang can turn off by name, as ``--no-<flag>`` (BooleanOptionalAction,
#: 0.5.23). Every other switch is bare: unset is its only off.
_NEGATABLE = frozenset({
    "dcp_replicate_q_proj", "dllm_fdfo", "enable_decoder_swa_bounded_replay",
    "enable_dsa_fused_indexer", "enable_fused_qk_norm_rope", "enable_tf32_matmul",
    "enable_tp_lm_head_all_to_all", "experts_shared_outer_loras", "lora_strict_loading",
    "mm_enable_dp_encoder", "ple_offload_embedding", "speculative_enable_w4a4_mxfp4_megamoe"})


def server_info(engine: SGLangEngine) -> dict[str, Any]:
    """The server's resolved arguments. ``/get_server_info`` is the name before 0.5.23."""
    try:
        return _get_json(f"{engine.base_url}/server_info")
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        return _get_json(f"{engine.base_url}/get_server_info")


def _reported(name: str, info: Mapping[str, Any], in_force: bool = False) -> Any:
    """What the server reports for ``name``. ``max_running_requests`` there is the startup
    argument, split evenly across attention-DP ranks; a rank's scheduler can lower its share
    to what its pools hold, and only ``internal_states`` shows it. ``in_force`` reads that
    lower cap, summed over the ranks."""
    if name == "cuda_graph_max_bs_decode" and info.get(name) is None:
        return ((info.get("cuda_graph_config") or {}).get("decode") or {}).get("max_bs")
    value = info[name]
    if in_force and name == "max_running_requests":
        per_dp = (info.get("internal_states") or [{}])[0].get(
            "effective_max_running_requests_per_dp")
        ranks = info.get("attn_dp_size") or 1
        if (isinstance(per_dp, int) and not isinstance(per_dp, bool) and per_dp > 0
                and (value is None or per_dp < max(1, value // ranks))):
            value = per_dp * ranks
    return value


def _same(asked: Any, runs: Any) -> bool:
    if isinstance(asked, bool) or isinstance(runs, bool):
        return asked is runs
    if isinstance(asked, int | float) and isinstance(runs, int | float):
        return math.isclose(asked, runs, rel_tol=1e-6)
    return asked == runs or str(asked) == str(runs)


def not_taken(config: Mapping[str, Any], info: Mapping[str, Any],
              accepted: Mapping[str, tuple[Any, Any]] | None = None,
              sized_caps: Collection[int] = (),
              ) -> dict[str, tuple[Any, Any]]:
    """``{argument: (asked, runs)}`` for each argument the server runs differently.

    ``accepted`` is ``{argument: (asked, runs)}`` from the baseline: the deployment's own
    arguments can be in any form SGLang resolves (``qwen25``, ``128k``, ``auto``), so one a
    launch still asks for the same way must run the same way, not read the same as asked. An
    argument the server doesn't report can't be checked and is left out.

    A running-request cap a launch asks for is compared with the cap in force, so a server
    that lowers it to what its pools hold fails. The baseline's own cap and one in
    ``sized_caps`` (caps the server picked itself on an earlier launch) are only compared
    with the argument: the cap in force under them follows the pools, which a candidate may
    resize.
    """
    split = (info.get("attn_dp_size") or 1) > 1
    out = {}
    for name, value in config.items():
        if value is None or name not in info or (split and name in _SPLIT_BY_ATTN_DP):
            continue
        asked = _ALIASES.get(name, {}).get(value, value) if isinstance(value, str) else value
        own = name == "max_running_requests" and value in sized_caps
        if accepted and name in accepted and accepted[name][0] == value:
            asked, own = accepted[name][1], True
        runs = _reported(name, info, in_force=not own)
        if not _same(asked, runs):
            out[name] = (value, runs)
    return out


#: The running requests SGLang starts from when the flag is unset, at least (0.5.23).
_UNSET_RUNNING = 2048


def sized_by_server(config: Mapping[str, Any], info: Mapping[str, Any]) -> dict[str, Any]:
    """The arguments ``config`` leaves to SGLang that it would resize on another launch, at
    values that start the same server."""
    out: dict[str, Any] = {}
    if isinstance(info.get("mem_fraction_static"), int | float):
        out["mem_fraction_static"] = info["mem_fraction_static"]
    attn_dp = info.get("attn_dp_size") or 1
    decode = (info.get("cuda_graph_config") or {}).get("decode") or {}
    if attn_dp == 1 and decode.get("backend") != "disabled" and decode.get("max_bs"):
        out["cuda_graph_max_bs_decode"] = decode["max_bs"]
    asked = info.get("max_running_requests")
    cap = (info.get("internal_states") or [{}])[0].get("effective_max_running_requests_per_dp")
    if isinstance(asked, int) and not isinstance(asked, bool):
        out["max_running_requests"] = asked  # SGLang set it: 48 on a speculative baseline
    elif isinstance(cap, int) and cap > 0:
        # Not the cap in force: that is what the pools hold, and a bigger pool must be able
        # to raise it. With the prefix cache off the flag sizes a hybrid model's state pool,
        # so there it is the cap.
        out["max_running_requests"] = (cap if info.get("disable_radix_cache")
                                       else max(cap, _UNSET_RUNNING)) * attn_dp
    return {k: v for k, v in out.items() if config.get(k) is None}


def _key(config: Mapping[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, default=str)


def _flag_args(name: str, value: Any) -> list[str]:
    flag = "--" + name.replace("_", "-")
    if value is None:
        return []
    if value is True:
        return [flag]
    if value is False:
        if name in _NEGATABLE:
            return ["--no-" + flag[2:]]
        raise ValueError(f"{flag} is a bare switch, with no way to say false")
    if isinstance(value, Mapping):
        return [flag, json.dumps(value, separators=(",", ":"))]
    if isinstance(value, list | tuple):
        return [flag, *map(str, value)]
    return [flag, str(value)]


def _algorithm(value: Any) -> Any:
    name = value.upper() if isinstance(value, str) else value
    return _ALIASES["speculative_algorithm"].get(name, name)


@dataclass
class SGLangArgsEngine(SGLangEngine):
    """An SGLang server whose knobs are read by SGLang's own argument names."""

    def knob_value(self, name: str) -> Any:
        value = _reported(name, server_info(self), in_force=True)
        if value is None:
            raise KeyError(name)
        return value


@dataclass
class SGLangArgsKind(SGLangKind):
    #: The baseline: the deployment's own launch arguments.
    base: Mapping[str, Any] = field(default_factory=dict)
    #: What the baseline's own arguments run as, from its first launch.
    _accepted: dict[str, tuple[Any, Any]] | None = field(default=None, init=False, repr=False)
    #: Configs whose running-request cap the server picked on an earlier launch, kept without a
    #: candidate naming it. A cap a candidate names is checked in force, whatever its value.
    _sized_cap_configs: set[str] = field(default_factory=set, init=False, repr=False)

    def base_config(self) -> Mapping[str, Any]:
        return dict(self.base)

    def knob(self, name: str) -> Knob | None:
        return Knob(name=name, default=self.base.get(name))

    def refusal(self, config: Mapping[str, Any]) -> str | None:
        return None

    def rejects(self, engine: Engine, knobs: Mapping[str, Any]) -> str | None:
        return None

    def merge(self, config: Mapping[str, Any], knobs: Mapping[str, Any]) -> Mapping[str, Any]:
        # Another speculative algorithm brings its own companions; the old ones would stay.
        name = "speculative_algorithm"
        changed = name in knobs and _algorithm(knobs[name]) != _algorithm(config.get(name))
        kept = {k: v for k, v in config.items()
                if not changed or not k.startswith("speculative_")}
        merged = {**kept, **knobs}
        if "max_running_requests" not in knobs and _key(config) in self._sized_cap_configs:
            self._sized_cap_configs.add(_key(merged))
        return merged

    def launch_argv(self, config: Mapping[str, Any], port: int) -> list[str]:
        owned = sorted(set(config) & set(_OWNED))
        if owned:
            raise ValueError(f"{owned} are set by the kind, not the config")
        argv = super().launch_argv({}, port)
        for name, value in config.items():
            argv += _flag_args(name, value)
        return argv

    def launch(self, config: Mapping[str, Any], *, traced: bool = False,
               labels: bool = True) -> SGLangArgsEngine:
        engine = super().launch(config, traced=traced, labels=labels)
        try:
            info = server_info(engine)
            if self._accepted is None and dict(config) == dict(self.base):
                self._accepted = {k: (v, _reported(k, info)) for k, v in config.items()
                                  if k in info}
            sized_cap = _key(config) in self._sized_cap_configs
            wrong = not_taken(config, info, self._accepted,
                              {config["max_running_requests"]} if sized_cap else ())
        except Exception as error:
            engine.stop()
            raise LaunchError(f"SGLang started, but its arguments could not be read: "
                              f"{error}") from error
        except BaseException:
            engine.stop()
            raise
        if wrong:
            engine.stop()
            raise LaunchError("SGLang runs other values than it was launched with: "
                              + ", ".join(f"{k} asked {a!r}, runs {r!r}"
                                          for k, (a, r) in sorted(wrong.items())))
        sized = sized_by_server(config, info)
        engine.config = {**config, **sized}
        if sized_cap or "max_running_requests" in sized:
            self._sized_cap_configs.add(_key(engine.config))
        return SGLangArgsEngine(**{f.name: getattr(engine, f.name) for f in fields(engine)})
