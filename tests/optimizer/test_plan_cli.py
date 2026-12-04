"""Offline plan CLI (gitm.optimizer.plan_cli, ENG-232): collector rows to a plan."""

from __future__ import annotations

import json
import os

import pytest

from gitm.agents.telemetry_snapshot import GPU_KEYS, KEYS
from gitm.optimizer.knob_table import defaults
from gitm.optimizer.plan_cli import (
    build_plan,
    graph_max_batch,
    main,
    parse_launch,
    resolved_backends,
    server_info_launch,
)
from tests.agents.test_telemetry_snapshot import Store

from .test_model_filter import DEEPSEEK_V4_FLASH, QWEN3_8B

LOG = ("(Worker pid=1) INFO [cuda.py:526] Using FLASH_ATTN attention backend out of potential "
       "backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].\n")
#: The collector's vLLM keys, by the snapshot's reading names.
KEY = {reading: keys["vllm"] for reading, keys in KEYS.items()}
#: Qwen3-8B at TP 8 x DP 1 on a full 8-GPU node.
LAUNCH = ["tensor_parallel_size=8", "data_parallel_size=1", "max_num_batched_tokens=8192",
          "max_num_seqs=256", "gpu_memory_utilization=0.9", "attention_backend=none"]


def overloaded_store() -> Store:
    """A window serving 5 of 10 offered req/s, TTFT well past a 0.5 s target, KV calm."""
    s = Store()
    s.gauge(KEY["running"], [200, 200, 200, 200])
    s.gauge(KEY["waiting"], [10, 30, 50, 70])
    s.gauge(KEY["kv_usage"], [0.4, 0.4, 0.4, 0.4])
    s.row(KEY["preemptions"], 0)
    s.row(KEY["finished"], 50, attributes={"finished_reason": "stop"})
    s.hist(KEY["ttft"], {"0.5": 5, "1.0": 10, "5.0": 100, "+Inf": 100},
           total=300.0)
    s.hist(KEY["itl"], {"0.01": 90, "0.025": 100, "+Inf": 100})
    s.row(KEY["tpot"], 0.5, sample_count=50)
    return s


@pytest.fixture
def files(tmp_path):
    s = overloaded_store()
    paths = {}
    for name, rows in (("metrics", s.rows), ("windows", s.windows)):
        p = tmp_path / f"{name}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        paths[name] = str(p)
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(QWEN3_8B))
    log = tmp_path / "engine.log"
    log.write_text(LOG)
    paths.update(config=str(cfg), log=str(log))
    return paths


def args(files, *extra):
    return ["--metrics", files["metrics"], "--windows", files["windows"],
            "--model-config", files["config"], "--gpus", "8", "--gpu-sku", "NVIDIA H200",
            "--ttft-slo", "0.5", "--tpot-slo", "0.025", "--offered-rate", "10",
            *[f"--launch={x}" for x in LAUNCH], *extra]


def test_text_plan_from_rows_names_its_inputs(files, capsys):
    assert main(args(files, "--engine-log", files["log"])) == 0
    out = capsys.readouterr().out
    assert out.startswith("ranking commit: ")
    assert "resolved auto: attention_backend=FLASH_ATTN" in out
    assert "overloaded 1.00 (flag)" in out
    assert "table value" in out  # no NVML here: the SKU's memory
    # Overloaded on a full TP 8 node: the joint layout moves lead topology.
    assert "data_parallel_size=2+tensor_parallel_size=4" in out
    # The engine's own pick is skipped: the next backend leads the kernels.
    assert "attention_backend=FLASHINFER" in out


def test_json_plan_carries_order_reasons_and_rejects(files, capsys):
    assert main(args(files, "--json")) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["engine"] == "vllm" and out["falling_behind"] is True
    # The whole order, no cap: every candidate that passed the filter, once.
    assert out["launches"] == 2 * len(out["abs"]) and len(out["abs"]) > 12
    assert len({ab["name"] for ab in out["abs"]}) == len(out["abs"])
    topo = [ab for ab in out["abs"] if ab["stage"] == "topology"]
    assert topo[0]["joint"] and topo[0]["with"] == {"tensor_parallel_size": 4}
    assert topo[0]["reasons"] and topo[0]["tier"] == 1  # only the flag suggests it
    assert all(r["why"] for r in out["rejected"])
    # No engine log: the slot may repeat the engine's pick, and says so.
    slot = next(ab for ab in out["abs"] if ab["explore"])
    assert any("auto and unread" in r for r in slot["reasons"])


def test_hbm_override_and_the_env_left_as_found(files, monkeypatch):
    monkeypatch.delenv("GITM_GPU_SKU", raising=False)
    s = overloaded_store()
    out = build_plan(s.rows, s.windows, model_config=QWEN3_8B,
                     launch=parse_launch(LAUNCH), gpus=8, ttft_slo_s=0.5, tpot_slo_s=0.025,
                     offered_rate=10, gpu_sku="NVIDIA H200", hbm_bytes=15e9)
    assert out["hbm_source"] == "--hbm-gb" and out["hbm_bytes"] == 15e9
    # About 16 GB of bf16 weights don't fit TP 1 on 15 GB cards x 0.9; TP 2 does.
    why = dict((c.name, w) for c, w in out["plan"].rejected)
    assert "weights don't fit" in why["data_parallel_size=8+tensor_parallel_size=1"]
    assert "data_parallel_size=4+tensor_parallel_size=2" not in why
    assert "GITM_GPU_SKU" not in os.environ


def test_parse_launch_values():
    assert parse_launch(["a=8", "b=0.9", "c=none", "d=true", "e=FLASH_ATTN"]) == {
        "a": 8, "b": 0.9, "c": None, "d": True, "e": "FLASH_ATTN"}
    with pytest.raises(ValueError, match="knob=value"):
        parse_launch(["tensor_parallel_size"])


@pytest.mark.parametrize("raw", ["NONE", "none"])
def test_graph_mode_none_is_a_mode_not_unset(raw):
    # vLLM upper-cases the mode, so either spelling turns graphs off.
    assert parse_launch([f"cudagraph_mode={raw}"]) == {"cudagraph_mode": "NONE"}


@pytest.mark.parametrize("extra, status", [
    (["cudagraph_mode=NONE"], "cant_tell"),  # eager: SM active spreads by itself
    ([], "fired"),                           # the engine default, graphs on
    (["cudagraph_mode=null"], "fired"),      # unset
])
def test_moe_imbalance_is_cant_tell_with_graphs_off(extra, status):
    s = overloaded_store()
    for dev in range(8):
        for t in range(4):
            s.rows.append({"window_id": "w1", "host_name": "h1", "device_id": dev,
                           "sample_ts": 1_793_000_000.0 + t, "key": GPU_KEYS["sm_active"],
                           "value": 0.2 + 0.1 * dev})
    launch = ["tensor_parallel_size=8", "data_parallel_size=1", "enable_expert_parallel=true",
              "max_cudagraph_capture_size=512", *extra]
    out = build_plan(s.rows, s.windows, model_config=DEEPSEEK_V4_FLASH,
                     launch=parse_launch(launch), gpus=8, ttft_slo_s=0.5, tpot_slo_s=0.025,
                     offered_rate=10, gpu_sku="NVIDIA H200", hbm_bytes=141e9, use_mla=True)
    moe = next(x for x in out["report"].signatures if x.name == "moe_imbalance")
    assert moe.status == status


def test_the_snapshot_reads_only_the_runs_gpus():
    # The host has 16 GPUs; the run uses 8, the busy ones.
    s = overloaded_store()
    for dev in range(16):
        for t in range(4):
            s.rows.append({"window_id": "w1", "host_name": "h1", "device_id": dev,
                           "sample_ts": 1_793_000_000.0 + t, "key": GPU_KEYS["gr_active"],
                           "value": 0.9 if dev < 8 else 0.0})
    out = build_plan(s.rows, s.windows, model_config=DEEPSEEK_V4_FLASH,
                     launch=parse_launch(["tensor_parallel_size=8", "data_parallel_size=1"]),
                     gpus=8, ttft_slo_s=0.5, tpot_slo_s=0.025, offered_rate=10,
                     gpu_sku="NVIDIA H200", hbm_bytes=141e9, use_mla=True)
    fields = out["snapshot"].fields
    assert fields["gpus"] == 8
    assert fields["gpu_gr_active_mean"] == pytest.approx(0.9)


def test_resolved_backends_reads_the_last_line():
    assert resolved_backends(LOG + LOG.replace("FLASH_ATTN attention", "TRITON_ATTN attention")
                             ) == {"attention_backend": "TRITON_ATTN"}
    assert resolved_backends("no backend line") == {}


def test_bad_input_exits_2(files, capsys):
    assert main(args(files, "--launch", "oops")) == 2
    assert "knob=value" in capsys.readouterr().err


def test_engine_log_answers_mla_and_unset_knobs_are_defaults(files, capsys):
    # FLASH_ATTN is not an MLA backend: MLA-only rows are rejected. Speculation isn't on the
    # command line, so it's the default (off), and its child's parent check rejects it.
    assert main(args(files, "--engine-log", files["log"], "--json")) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["is_mla"] is False and out["mla_source"] == "engine log"
    why = {r["name"]: r["why"] for r in out["rejected"]}
    assert "attention_kinds" in why["attention_backend=FLASHMLA"]
    assert "attention_kinds" in why["dcp_q_replicate=True"]
    assert "speculative_method" in why["num_speculative_tokens=5"]
    # --partial-launch: left out is can't tell, so the parent check can't reject.
    assert main(args(files, "--engine-log", files["log"], "--json", "--partial-launch")) == 0
    partial = json.loads(capsys.readouterr().out)
    assert "num_speculative_tokens=5" not in {r["name"] for r in partial["rejected"]}


def test_a_partial_launch_leaves_an_omitted_layout_unknown(files, capsys):
    # TP isn't given: a partial launch must not read it as TP 1, which would reject every
    # DCP candidate on its TP >= 2 requirement.
    a = [x for x in args(files, "--json", "--partial-launch")
         if x != "--launch=tensor_parallel_size=8"]
    assert main(a) == 0
    out = json.loads(capsys.readouterr().out)
    rejected = {r["name"] for r in out["rejected"]}
    assert not any(n.startswith("decode_context_parallel_size=") for n in rejected)
    # A complete launch without TP is the default (TP 1), and DCP is rejected.
    a = [x for x in args(files, "--json") if x != "--launch=tensor_parallel_size=8"]
    assert main(a) == 0
    out = json.loads(capsys.readouterr().out)
    assert any(r["name"] == "decode_context_parallel_size=2" for r in out["rejected"])


def test_mla_from_backends():
    from gitm.optimizer.plan_cli import mla_from_backends
    assert mla_from_backends(LOG) is False
    assert mla_from_backends("Using FLASHMLA attention backend out of ...") is True
    # A hybrid model logs one line per layer kind: any MLA backend means MLA.
    assert mla_from_backends(LOG + "Using FLASHMLA attention backend\n") is True
    assert mla_from_backends("nothing") is None


def test_dcgm_rows_reach_the_signatures(files, tmp_path, capsys):
    # GPUs mostly idle while 200 requests run: host bound fires from the collector's rows.
    rows = [json.loads(x) for x in open(files["metrics"])]
    for dev in range(8):
        for t in range(4):
            rows.append({"window_id": "w1", "host_name": "h1", "sample_ts": 1_793_000_000.0 + t,
                         "key": GPU_KEYS["gr_active"], "value": 0.2, "device_id": dev})
            rows.append({"window_id": "w1", "host_name": "h1", "sample_ts": 1_793_000_000.0 + t,
                         "key": GPU_KEYS["sm_active"], "value": 0.2, "device_id": dev})
    p = tmp_path / "metrics_dcgm.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    a = args(files, "--json")
    a[a.index("--metrics") + 1] = str(p)
    assert main(a) == 0
    out = json.loads(capsys.readouterr().out)
    sig = {s["name"]: s for s in out["signatures"]}
    assert sig["host_bound"]["status"] == "fired"
    # Qwen3-8B is dense: MoE imbalance doesn't apply.
    assert sig["moe_imbalance"]["status"] == "quiet"
    assert out["snapshot"]["fields"]["gpus"] == 8


def test_the_log_gives_the_capture_size_the_engine_computed():
    line = ("INFO [core.py:129] Initializing a V1 LLM engine (v0.31.0) with config: ... "
            "'max_cudagraph_capture_size': 256, 'dynamic_shapes_config': {...}")
    assert resolved_backends(LOG + line) == {"attention_backend": "FLASH_ATTN",
                                             "max_cudagraph_capture_size": 256}


def test_the_log_gives_the_token_budget_the_engine_chose(files, tmp_path, capsys):
    # vLLM picks its budget from the usage context and GPU, so the table has no default for
    # it: without a launch value its steps have no start and aren't planned.
    line = ("(EngineCore_DP0 pid=1) INFO 12-02 10:00:00 [scheduler.py:309] Chunked prefill "
            "is enabled with max_num_batched_tokens=8192.\n")
    assert resolved_backends(LOG + line)["max_num_batched_tokens"] == 8192
    a = [x for x in args(files, "--json") if x != "--launch=max_num_batched_tokens=8192"]

    def budget_names(key, log=None):
        assert main(a + (["--engine-log", log] if log else [])) == 0
        out = json.loads(capsys.readouterr().out)
        return {r["name"] for r in out[key] if r["concept"] == "max_num_batched_tokens"}

    assert budget_names("abs", files["log"]) == set()
    assert budget_names("unplanned", files["log"])
    log = tmp_path / "engine_budget.log"
    log.write_text(LOG + line)
    assert budget_names("abs", str(log)) == {"max_num_batched_tokens=4096",
                                             "max_num_batched_tokens=16384",
                                             "max_num_batched_tokens=2048",
                                             "max_num_batched_tokens=32768"}


@pytest.mark.parametrize("launch, partial, want", [
    # A complete vLLM launch that leaves the mode unset runs the default, graphs on.
    ({"cudagraph_mode": None, "max_cudagraph_capture_size": 256}, False, 256),
    ({"cudagraph_mode": "PIECEWISE", "max_cudagraph_capture_size": 256}, False, 256),
    ({"cudagraph_mode": "NONE", "max_cudagraph_capture_size": 256}, False, None),
    ({"cudagraph_mode": None, "max_cudagraph_capture_size": None}, False, None),
    # Eager forced: no graphs, whatever the mode.
    ({"cudagraph_mode": None, "max_cudagraph_capture_size": 256, "enforce_eager": True},
     False, None),
    ({"cudagraph_mode": None, "max_cudagraph_capture_size": 256, "disable_cuda_graph": True},
     False, None),
    # A partial launch that doesn't say is can't tell.
    ({"max_cudagraph_capture_size": 256}, True, None),
])
def test_an_unset_graph_mode_is_the_engine_default(launch, partial, want):
    assert graph_max_batch("vllm", launch, defaults("vllm"), partial) == want



#: What SGLang 0.5.23's /server_info says about the attention backend when
#: --attention-backend isn't given: the backend it resolved, never None.
SERVER_INFO = {"version": "0.5.23", "attention_backend": "fa3",
               "prefill_attention_backend": None, "decode_attention_backend": None}


def sglang_files(files, tmp_path):
    s = overloaded_store()
    for w in s.windows:
        w["engine_name"] = "sglang"
    windows = tmp_path / "windows_sglang.jsonl"
    windows.write_text("".join(json.dumps(r) + "\n" for r in s.windows))
    info = tmp_path / "server_info.json"
    info.write_text(json.dumps(SERVER_INFO))
    return {**files, "windows": str(windows), "server_info": str(info)}


def test_qwen3_on_sglang_rejects_mla_backends_and_skips_its_own_pick(files, tmp_path, capsys):
    f = sglang_files(files, tmp_path)
    assert main(args(f, "--server-info", f["server_info"], "--json")) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["engine"] == "sglang"
    assert out["is_mla"] is False and out["mla_source"] == "SGLang 0.5.23 architecture list"
    why = {r["name"]: r["why"] for r in out["rejected"]}
    assert "attention_kinds" in why["attention_backend=FLASHMLA"]
    assert "attention_kinds" in why["attention_backend=TRITON_MLA"]
    assert "no-op" in why["attention_backend=FLASH_ATTN"]  # SGLang's fa3
    assert out["resolved"] == {"attention_backend": "fa3"}
    ab_names = [ab["name"] for ab in out["abs"]]
    assert "attention_backend=FLASHINFER" in ab_names
    assert "attention_backend=FLASH_ATTN" not in ab_names


def test_use_mla_still_wins_on_sglang(files, tmp_path, capsys):
    f = sglang_files(files, tmp_path)
    assert main(args(f, "--server-info", f["server_info"], "--use-mla", "true", "--json")) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["is_mla"] is True and out["mla_source"] == "--use-mla"


@pytest.mark.parametrize(("mla", "own", "other"), [
    ((), "TRITON_ATTN", "TRITON_MLA"),
    (("--use-mla", "true"), "TRITON_MLA", "TRITON_ATTN"),
])
def test_sglangs_triton_pick_is_skipped_once_mla_is_known(files, tmp_path, capsys, mla, own,
                                                          other):
    # SGLang spells both Triton backends "triton"; MLA says which one it runs.
    f = sglang_files(files, tmp_path)
    (tmp_path / "server_info.json").write_text(
        json.dumps({**SERVER_INFO, "attention_backend": "triton"}))
    assert main(args(f, "--server-info", f["server_info"], *mla, "--json")) == 0
    out = json.loads(capsys.readouterr().out)
    why = {r["name"]: r["why"] for r in out["rejected"]}
    assert "no-op" in why[f"attention_backend={own}"]
    assert "attention_kinds" in why[f"attention_backend={other}"]


def test_each_engine_reads_only_its_own_report(files, tmp_path, capsys):
    # vLLM's backend regex also matches SGLang's "Using hybrid attention backend ..." line,
    # which would read as "not MLA" on an MLA model. Each source is for one engine.
    f = sglang_files(files, tmp_path)
    assert main(args(f, "--engine-log", files["log"])) == 2
    assert "--server-info" in capsys.readouterr().err
    assert main(args(files, "--server-info", f["server_info"])) == 2
    assert "--engine-log" in capsys.readouterr().err


#: The fields the plan reads of a real /get_server_info (SGLang 0.5.23, Kimi K2.6 at TP 8).
KIMI_INFO = {
    "version": "0.5.23", "model_path": "moonshotai/Kimi-K2.6", "tp_size": 8, "dp_size": 1,
    "pp_size": 1, "ep_size": 1, "attn_dp_size": 1, "attention_backend": "fa3",
    "chunked_prefill_size": 8192, "mem_fraction_static": 0.8060263867187499,
    "max_running_requests": None, "schedule_policy": "fcfs", "speculative_algorithm": None,
    "cuda_graph_max_bs_decode": None, "cuda_graph_config": {"decode": {"max_bs": 512}},
    "internal_states": [{"effective_max_running_requests_per_dp": 2048}]}


def test_server_info_gives_the_resolved_launch():
    launch = server_info_launch(KIMI_INFO)
    assert launch["attention_backend"] == "fa3"
    assert launch["max_num_batched_tokens"] == 8192
    assert launch["gpu_memory_utilization"] == pytest.approx(0.806, abs=1e-3)
    assert launch["max_num_seqs"] == 2048
    assert launch["max_cudagraph_capture_size"] == 512
    assert launch["enable_expert_parallel"] is False
    assert launch["tensor_parallel_size"] == 8
    assert server_info_launch({}) == {}


def test_the_running_cap_is_the_one_in_force_not_the_flag():
    info = {**KIMI_INFO, "max_running_requests": 4096,
            "internal_states": [{"effective_max_running_requests_per_dp": 48}]}
    assert server_info_launch(info)["max_num_seqs"] == 48


def test_server_info_under_attention_dp_is_put_back_to_the_flags():
    # Flags 8192 / 1.0 resolve to 2048 / 0.3 at attention DP 4, and the cap is per rank.
    launch = server_info_launch({**KIMI_INFO, "attn_dp_size": 4, "chunked_prefill_size": 2048,
                                 "schedule_conservativeness": 0.3})
    assert launch["max_num_batched_tokens"] == 8192
    assert launch["schedule_conservativeness"] == 1.0
    assert launch["max_num_seqs"] == 8192
    off = server_info_launch({**KIMI_INFO, "attn_dp_size": 4, "chunked_prefill_size": -1})
    assert off["max_num_batched_tokens"] == -1


def test_server_info_tells_the_checkpoints_mtp_head_from_a_draft_model():
    spec = {**KIMI_INFO, "speculative_algorithm": "EAGLE", "speculative_draft_model_path": None}
    assert server_info_launch(spec)["speculative_method"] == "EAGLE"
    spec["speculative_draft_model_path"] = "some/draft"
    assert server_info_launch(spec)["speculative_method"] != "EAGLE"


def test_server_info_reads_graphs_off():
    off = {**KIMI_INFO, "cuda_graph_config": {"decode": {"backend": "disabled", "max_bs": 512}}}
    assert server_info_launch(off)["max_cudagraph_capture_size"] is None


def test_a_plan_steps_from_the_values_the_server_runs(files, tmp_path, capsys):
    f = sglang_files(files, tmp_path)
    (tmp_path / "server_info.json").write_text(json.dumps({**KIMI_INFO, "tp_size": 1}))
    base = [a for a in args(f, "--json") if not a.startswith("--launch=")]

    def planned(*extra):
        assert main([*base, *extra]) == 0
        return {a["name"] for a in json.loads(capsys.readouterr().out)["abs"]}

    stepped = {"max_num_batched_tokens=4096", "max_num_seqs=1024"}
    assert not stepped & planned()
    with_info = planned("--server-info", f["server_info"])
    assert stepped <= with_info
    # A --launch value wins over the server's.
    assert "attention_backend=FLASH_ATTN" not in with_info
    assert "attention_backend=FLASH_ATTN" in planned(
        "--server-info", f["server_info"], "--launch", "attention_backend=flashinfer")


@pytest.mark.parametrize("launch, partial, want", [
    # SGLang has no graph mode: graphs are on unless disabled.
    ({"max_cudagraph_capture_size": 256}, False, 256),
    ({"max_cudagraph_capture_size": 256, "disable_cuda_graph": True}, False, None),
    ({"max_cudagraph_capture_size": None}, False, None),
    # A partial launch has to say graphs are on.
    ({"max_cudagraph_capture_size": 256}, True, None),
    ({"max_cudagraph_capture_size": 256, "disable_cuda_graph": False}, True, 256),
])
def test_sglang_graphs_are_on_unless_disabled(launch, partial, want):
    assert graph_max_batch("sglang", launch, defaults("sglang"), partial) == want
