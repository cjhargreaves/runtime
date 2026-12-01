"""``python -m gitm.cutover {proxy,promote,rollback,demo}``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from gitm.cutover.switch import CutoverError, promote, rollback, run_demo


def _cmd_proxy(argv: list[str]) -> int:
    from gitm.cutover.proxy import main as proxy_main
    return proxy_main(argv)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in {"-h", "--help"}:
        print(
            "usage: python -m gitm.cutover {proxy,promote,rollback,demo} ...\n"
            "  proxy     start the drain/swap front door\n"
            "  promote   flip upstream to canary (ENG-81 gated)\n"
            "  rollback  flip upstream back after a failed verdict\n"
            "  demo      one promote + one forced rollback (pass harness)",
            file=sys.stderr,
        )
        return 0 if argv and argv[0] in {"-h", "--help"} else 2

    cmd, rest = argv[0], argv[1:]
    if cmd == "proxy":
        return _cmd_proxy(rest)

    ap = argparse.ArgumentParser(prog=f"python -m gitm.cutover {cmd}")
    ap.add_argument("--admin-socket", type=Path, required=True)
    ap.add_argument("--health-window", type=Path, required=True,
                    help="ENG-81 node_health_window.json")
    ap.add_argument("--out", type=Path, required=True, help="Run record JSON path")
    ap.add_argument("--drain-timeout", type=float, default=120.0)
    ap.add_argument("--run-id", default=None)

    if cmd == "promote":
        ap.add_argument("--canary-url", required=True)
        ap.add_argument("--cause", default="promote")
        a = ap.parse_args(rest)
        try:
            result = promote(
                admin_socket=a.admin_socket,
                canary_url=a.canary_url,
                node_health_window=a.health_window,
                run_record_path=a.out,
                drain_timeout_s=a.drain_timeout,
                cause=a.cause,
                run_id=a.run_id,
            )
        except CutoverError as exc:
            print(f"cutover promote: {exc}", file=sys.stderr)
            return 1
        print(json.dumps({"swap": result["swap"], "state": result["record"]["state"]}, indent=2))
        return 0

    if cmd == "rollback":
        ap.add_argument("--stable-url", required=True)
        ap.add_argument("--reason", required=True)
        ap.add_argument("--cause", default="failed_verdict")
        a = ap.parse_args(rest)
        try:
            result = rollback(
                admin_socket=a.admin_socket,
                stable_url=a.stable_url,
                node_health_window=a.health_window,
                run_record_path=a.out,
                reason=a.reason,
                drain_timeout_s=a.drain_timeout,
                cause=a.cause,
                run_id=a.run_id,
            )
        except CutoverError as exc:
            print(f"cutover rollback: {exc}", file=sys.stderr)
            return 1
        print(json.dumps({"swap": result["swap"], "state": result["record"]["state"]}, indent=2))
        return 0

    if cmd == "demo":
        ap.add_argument("--canary-url", required=True)
        ap.add_argument("--stable-url", required=True)
        ap.add_argument("--fail-reason", default="failed_verdict:demo")
        a = ap.parse_args(rest)
        try:
            result = run_demo(
                admin_socket=a.admin_socket,
                canary_url=a.canary_url,
                stable_url=a.stable_url,
                node_health_window=a.health_window,
                run_record_path=a.out,
                drain_timeout_s=a.drain_timeout,
                fail_reason=a.fail_reason,
                run_id=a.run_id,
            )
        except CutoverError as exc:
            print(f"cutover demo: {exc}", file=sys.stderr)
            return 1
        print(json.dumps({
            "promote": result["promote"],
            "rollback": result["rollback"],
            "state": result["record"]["state"],
            "events": [
                {"state": e["state"], "drained": e["drained"]}
                for e in result["record"]["cutover_events"]
            ],
            "out": str(a.out),
        }, indent=2))
        return 0

    print(f"unknown command: {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
