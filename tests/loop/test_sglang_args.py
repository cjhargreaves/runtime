"""SGLang launched with any server argument (gitm.engines.sglang_args), no GPU.

The launches run a real child process that parses the flags the way ``sglang.launch_server``
does, reports them on ``/server_info``, and turns mixed chunk off under n-gram speculation, as
SGLang 0.5.23 does. Left unset, the memory fraction follows the chunk and graph sizes, the
graph size the running cap, and the cap is 48 under speculation.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

import pytest

from gitm.engines.interface import LaunchError
from gitm.engines.sglang import SGLangKind
from gitm.engines.sglang_args import (
    _NEGATABLE,
    SGLangArgsKind,
    not_taken,
    server_info,
    sized_by_server,
)
from gitm.optimizer.knob_table import candidates

SERVER = '''
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
args, info = sys.argv[1:], {"version": "0.5.23", "enable_mixed_chunk": False,
                            "max_running_requests": None, "schedule_policy": "fcfs"}
while args:
    name = args.pop(0)[2:].replace("-", "_")
    value = args.pop(0) if args and not args[0].startswith("--") else True
    for cast in (int, float):
        try:
            value = cast(value) if isinstance(value, str) else value
        except ValueError:
            pass
    info[name] = value
info["tool_call_parser"] = {"qwen25": "qwen"}.get(info.get("tool_call_parser"))
if info.get("speculative_algorithm") == "NGRAM":
    info["enable_mixed_chunk"] = False
asked = info["max_running_requests"]
chunk = info.setdefault("chunked_prefill_size", 8192)
graph = info.get("cuda_graph_max_bs_decode") or min(256, asked or 256)
info.setdefault("mem_fraction_static", round(0.9 - chunk / 1e5 - graph / 1e4, 4))
if asked is None and info.get("speculative_algorithm"):
    info["max_running_requests"] = asked = 48
info["cuda_graph_config"] = {"decode": {"max_bs": graph}}
info["internal_states"] = [{"effective_max_running_requests_per_dp": min(asked or 4096, 64)}]
PATHS = {"/health": {}, "/%s": info}

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def do_GET(self):
        if self.path not in PATHS and self.path != "/get_server_info":
            return self.send_error(404)
        body = json.dumps(PATHS.get(self.path, info)).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

HTTPServer(("127.0.0.1", info["port"]), Handler).serve_forever()
'''


@dataclass
class StandInKind(SGLangArgsKind):
    info_path: str = "server_info"

    def launch_argv(self, config, port):
        argv = super().launch_argv(config, port)
        path = self.log_dir / "server.py"
        path.write_text(SERVER % self.info_path)
        return [sys.executable, str(path), *argv[3:]]


@pytest.fixture
def kind(tmp_path, monkeypatch):
    real = time.sleep
    monkeypatch.setattr(time, "sleep", lambda s: real(min(s, 0.05)))  # the health poll's 2 s
    return StandInKind(model="m", log_dir=tmp_path, ready_timeout_s=30.0)


def argv_of(config, **kw):
    argv = SGLangArgsKind(model="m", **kw).launch_argv(config, port=30000)
    return argv[argv.index("--enable-metrics") + 1:]


def test_a_config_is_sglangs_own_arguments():
    assert argv_of({"max_running_requests": 256, "enable_mixed_chunk": True,
                    "mem_fraction_static": 0.903, "attention_backend": "fa3",
                    "context_length": None}) == [
        "--max-running-requests", "256", "--enable-mixed-chunk",
        "--mem-fraction-static", "0.903", "--attention-backend", "fa3"]
    assert argv_of({"json_model_override_args": {"a": 1}, "cuda_graph_bs_decode": [1, 2]}) == [
        "--json-model-override-args", '{"a":1}', "--cuda-graph-bs-decode", "1", "2"]


def test_the_base_is_the_deployments_own_launch():
    kind = SGLangArgsKind(model="m", base={"max_running_requests": 64})
    base = kind.base_config()
    assert dict(base) == {"max_running_requests": 64}
    assert kind.knob("max_running_requests").default == 64
    assert kind.knob("enable_mixed_chunk").default is None
    assert kind.merge(base, {"max_running_requests": 128, "page_size": 16}) == {
        "max_running_requests": 128, "page_size": 16}
    assert dict(kind.base_config()) == {"max_running_requests": 64}


@pytest.mark.parametrize("config, match", [
    ({"enable_mixed_chunk": False}, "enable-mixed-chunk"), ({"model_path": "other"}, "model_path"),
    ({"revision": "x"}, "revision"), ({"port": 1}, "port")])
def test_what_cant_be_launched_is_a_launch_error_before_a_server_starts(kind, config, match):
    with pytest.raises(LaunchError, match=match):
        kind.launch(config)
    assert not list(kind.log_dir.glob("*.log"))


def test_every_table_candidate_has_a_launch_but_a_bare_switchs_off():
    unlaunchable, bare_offs = set(), set()
    for c in candidates("sglang"):
        name = c.flag[2:].replace("-", "_")
        if c.engine_value is False and name not in _NEGATABLE:
            bare_offs.add(c.name)
        try:
            argv = argv_of({name: c.engine_value})
        except ValueError:
            unlaunchable.add(c.name)
            continue
        want = ([c.flag] if c.engine_value is True else ["--no-" + c.flag[2:]]
                if c.engine_value is False else [c.flag, str(c.engine_value)])
        assert argv == want, c.name
    assert unlaunchable == bare_offs


def test_a_switch_sglang_can_negate_is_turned_off_by_name():
    assert argv_of({"dcp_replicate_q_proj": False}) == ["--no-dcp-replicate-q-proj"]
    assert argv_of({"dcp_replicate_q_proj": True}) == ["--dcp-replicate-q-proj"]


def test_a_launch_the_server_took_runs_under_its_config(kind):
    config = {"max_running_requests": 48, "enable_mixed_chunk": True,
              "mem_fraction_static": 0.9029999, "schedule_policy": "lpm"}
    engine = kind.launch(config)
    try:
        assert config.items() <= engine.config.items() and engine.version == "0.5.23"
        assert server_info(engine)["max_running_requests"] == 48
    finally:
        engine.stop()


def test_a_cap_the_server_lowers_to_what_its_pools_hold_fails_the_launch(kind):
    with pytest.raises(LaunchError, match="max_running_requests asked 256, runs 64"):
        kind.launch({"max_running_requests": 256})


def test_a_setting_the_server_turned_off_fails_the_launch_and_stops_the_server(kind, monkeypatch):
    engines = []
    real = SGLangKind.launch
    monkeypatch.setattr(SGLangKind, "launch",
                        lambda self, *a, **k: engines.append(real(self, *a, **k)) or engines[-1])
    with pytest.raises(LaunchError, match="enable_mixed_chunk asked True, runs False"):
        kind.launch({"enable_mixed_chunk": True, "speculative_algorithm": "NGRAM"})
    (engine,) = engines
    assert engine.stopped
    with pytest.raises(OSError):
        os.kill(engine.process.pid, 0)


def run(kind, config):
    engine = kind.launch(config)
    try:
        info = server_info(engine)
        return dict(engine.config), {k: info.get(k) for k in (
            "mem_fraction_static", "max_running_requests", "chunked_prefill_size",
            "speculative_algorithm")} | {"graph": info["cuda_graph_config"]["decode"]["max_bs"]}
    finally:
        engine.stop()


def test_a_launch_built_on_another_changes_only_what_it_names(kind):
    base, stock = run(kind, kind.base_config())
    for knobs, moved in (({"chunked_prefill_size": 32768}, {"chunked_prefill_size": 32768}),
                         ({"max_running_requests": 32}, {"max_running_requests": 32}),
                         ({"cuda_graph_max_bs_decode": 512}, {"graph": 512}),
                         ({"speculative_algorithm": "EAGLE"}, {"speculative_algorithm": "EAGLE"})):
        _, info = run(kind, kind.merge(base, knobs))
        assert info == {**stock, "max_running_requests": 2048, **moved}, knobs


def test_the_deployments_own_arguments_may_resolve_to_another_spelling(kind):
    kind.base = {"tool_call_parser": "qwen25"}
    base, _ = run(kind, kind.base_config())
    run(kind, kind.merge(base, {"page_size": 16}))
    # Asked for in a candidate, the same mismatch is a setting the server didn't take.
    with pytest.raises(LaunchError, match="tool_call_parser"):
        StandInKind(model="m", log_dir=kind.log_dir, ready_timeout_s=30.0).launch(
            {"tool_call_parser": "qwen25"})


def test_a_deployment_argument_a_candidate_turns_off_is_still_caught(kind):
    kind.base = {"enable_mixed_chunk": True}
    base, _ = run(kind, kind.base_config())
    with pytest.raises(LaunchError, match="enable_mixed_chunk"):
        kind.launch(kind.merge(base, {"speculative_algorithm": "NGRAM"}))


def test_another_speculative_algorithm_drops_the_first_ones_companions():
    kind = SGLangArgsKind(model="m")
    mtp = {"speculative_algorithm": "EAGLE", "speculative_eagle_topk": 1, "page_size": 16}
    assert kind.merge(mtp, {"speculative_algorithm": "NGRAM", "speculative_num_draft_tokens": 5}) == {
        "page_size": 16, "speculative_algorithm": "NGRAM", "speculative_num_draft_tokens": 5}
    assert kind.merge(mtp, {"speculative_num_steps": 2}) == {**mtp, "speculative_num_steps": 2}
    for same in ("EAGLE", "NEXTN", "eagle"):
        assert kind.merge(mtp, {"speculative_algorithm": same, "speculative_num_steps": 2}) == {
            **mtp, "speculative_algorithm": same, "speculative_num_steps": 2}


def test_a_speculative_baseline_is_rebuilt_with_the_cap_it_ran(kind):
    kind.base = {"speculative_algorithm": "EAGLE"}
    base, first = run(kind, kind.base_config())
    _, again = run(kind, base)
    assert first["max_running_requests"] == again["max_running_requests"] == 48


def test_a_cap_a_candidate_names_is_checked_in_force_though_the_server_once_sized_it(kind):
    base, _ = run(kind, kind.base_config())
    assert base["max_running_requests"] == 2048  # sized by the server, runs 64
    kept, _ = run(kind, kind.merge(base, {"max_running_requests": 32, "page_size": 16}))
    with pytest.raises(LaunchError, match="max_running_requests asked 2048, runs 64"):
        kind.launch(kind.merge(kept, {"max_running_requests": 2048}))
    run(kind, kind.merge(base, {"page_size": 16}))  # inherited, so compared with the argument


def test_the_running_request_cap_reads_as_the_one_in_force(kind):
    engine = kind.launch(kind.base_config())
    try:
        assert engine.config["max_running_requests"] == 2048
        assert engine.knob_value("max_running_requests") == 64
    finally:
        engine.stop()


def test_a_knob_is_read_by_the_name_it_launches_by(kind):
    engine = kind.launch({"max_running_requests": 32, "schedule_policy": "lpm"})
    try:
        assert engine.knob_value("max_running_requests") == 32
        assert engine.knob_value("schedule_policy") == "lpm"
        for missing in ("no_such_argument", "speculative_algorithm"):  # unknown, unset
            with pytest.raises(KeyError):
                engine.knob_value(missing)
    finally:
        engine.stop()


def test_an_interrupt_while_reading_the_server_stops_it(kind, monkeypatch):
    engines = []

    def interrupted(engine):
        engines.append(engine)
        raise KeyboardInterrupt

    monkeypatch.setattr("gitm.engines.sglang_args.server_info", interrupted)
    with pytest.raises(KeyboardInterrupt):
        kind.launch({})
    assert engines[0].stopped


def test_a_kept_setting_survives_the_next_launch(kind):
    base, _ = run(kind, kind.base_config())
    kept, _ = run(kind, kind.merge(base, {"mem_fraction_static": 0.95}))
    config, info = run(kind, kind.merge(kept, {"cuda_graph_max_bs_decode": 512}))
    assert info["mem_fraction_static"] == config["mem_fraction_static"] == 0.95


@pytest.mark.parametrize("info, sized", [
    ({}, {}),
    ({"mem_fraction_static": 0.83}, {"mem_fraction_static": 0.83}),
    ({"max_running_requests": 48,
      "internal_states": [{"effective_max_running_requests_per_dp": 44}]},
     {"max_running_requests": 48}),
    ({"cuda_graph_config": {"decode": {"backend": "disabled", "max_bs": 256}}}, {}),
    # A pool binds: asking for more lets a bigger pool raise the cap.
    ({"internal_states": [{"effective_max_running_requests_per_dp": 44}]},
     {"max_running_requests": 2048}),
    ({"internal_states": [{"effective_max_running_requests_per_dp": 4096}]},
     {"max_running_requests": 4096}),
    # With the prefix cache off the flag sizes the state pool, so it stays what it was.
    ({"internal_states": [{"effective_max_running_requests_per_dp": 197}],
      "disable_radix_cache": True}, {"max_running_requests": 197}),
    ({"attn_dp_size": 4, "mem_fraction_static": 0.8,
      "cuda_graph_config": {"decode": {"max_bs": 64}},
      "internal_states": [{"effective_max_running_requests_per_dp": 512}]},
     {"mem_fraction_static": 0.8, "max_running_requests": 8192}),
])
def test_what_the_server_sized_is_kept_for_the_next_launch(info, sized):
    assert sized_by_server({}, info) == sized
    asked = {"mem_fraction_static": 0.5, "max_running_requests": 8, "cuda_graph_max_bs_decode": 4}
    assert sized_by_server(asked, info) == {}


def test_a_server_before_the_rename_is_read_by_the_old_path(kind):
    kind.info_path = "no_such_path"
    engine = kind.launch({"max_running_requests": 8})
    try:
        assert server_info(engine)["max_running_requests"] == 8
    finally:
        engine.stop()


@pytest.mark.parametrize("config, info, wrong", [
    ({"a": 1}, {}, {}),  # not reported: can't be checked
    ({"a": None}, {"a": 3}, {}),
    ({"chunked_prefill_size": 4096}, {"chunked_prefill_size": 8192},
     {"chunked_prefill_size": (4096, 8192)}),
    ({"mem_fraction_static": 0.903}, {"mem_fraction_static": 0.9030000001}, {}),
    ({"page_size": 1}, {"page_size": True}, {"page_size": (1, True)}),
    ({"speculative_algorithm": "NEXTN"}, {"speculative_algorithm": "EAGLE"}, {}),
    ({"speculative_algorithm": "EAGLE"}, {"speculative_algorithm": None},
     {"speculative_algorithm": ("EAGLE", None)}),
    ({"cuda_graph_max_bs_decode": 256},
     {"cuda_graph_max_bs_decode": None, "cuda_graph_config": {"decode": {"max_bs": 256}}}, {}),
    ({"cuda_graph_max_bs_decode": 256},
     {"cuda_graph_max_bs_decode": None, "cuda_graph_config": {"decode": {"max_bs": 48}}},
     {"cuda_graph_max_bs_decode": (256, 48)}),
    # Attention DP splits the chunk per rank.
    ({"chunked_prefill_size": 8192}, {"chunked_prefill_size": 2048, "attn_dp_size": 4}, {}),
    # The scheduler lowers the running-request cap to what its pools hold, per DP rank.
    ({"max_running_requests": 256}, {"max_running_requests": 256,
     "internal_states": [{"effective_max_running_requests_per_dp": 64}]},
     {"max_running_requests": (256, 64)}),
    ({"max_running_requests": 256}, {"max_running_requests": 256, "attn_dp_size": 4,
     "internal_states": [{"effective_max_running_requests_per_dp": 64}]}, {}),
    ({"max_running_requests": 250}, {"max_running_requests": 250, "attn_dp_size": 4,
     "internal_states": [{"effective_max_running_requests_per_dp": 62}]}, {}),
    ({"max_running_requests": 256}, {"max_running_requests": 256, "attn_dp_size": 4,
     "internal_states": [{"effective_max_running_requests_per_dp": 40}]},
     {"max_running_requests": (256, 160)}),
])
def test_what_the_server_runs_is_compared_with_what_was_asked(config, info, wrong):
    assert not_taken(config, info) == wrong


def test_a_cap_the_server_sized_or_the_baseline_ran_is_only_compared_with_its_argument():
    info = {"max_running_requests": 2048,
            "internal_states": [{"effective_max_running_requests_per_dp": 64}]}
    config = {"max_running_requests": 2048}
    assert not_taken(config, info) == {"max_running_requests": (2048, 64)}
    assert not_taken(config, info, sized_caps={2048}) == {}
    listed = {"cuda_graph_bs_decode": [1, 2, 4]}
    assert not_taken(listed, listed, sized_caps={2048}) == {}
    assert not_taken(config, info, accepted={"max_running_requests": (2048, 2048)}) == {}
