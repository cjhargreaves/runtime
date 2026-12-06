"""``gitm offline``: run the six MVP stages for one deployment.

    gitm offline run --config examples/offline/qwen3-sglang-lab.yaml

The config file (:mod:`gitm.offline.config`) says what the customer runs, where
its telemetry or traffic is, the SLO, and how hard to search. The two flags
here are about this run, not the deployment: ``--no-search`` runs everything up
to the search stage and builds no engine, which checks a config, a trace and
the wiring off the GPU; ``--scratch`` puts the run somewhere other than
``$GITM_SCRATCH``.

Every stage writes its own file into ``<scratch>/runs/offline-<run id>/``, next
to ``config.json`` (the config with its defaults filled in), and the command
prints ``pipeline.json``: which stages ran, which are blocked and on whom, and
the SLO the run is judged against.
"""

from __future__ import annotations

import argparse
import json
import sys

from gitm.offline.config import ConfigError, load
from gitm.offline.pipeline import PipelineConfig
from gitm.offline.pipeline import run as run_pipeline
from gitm.offline.stages import FAILED


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gitm offline", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="Run the six stages for the deployment a config describes.")
    run.add_argument("--config", required=True, metavar="FILE",
                     help="The offline config (YAML); see examples/offline/.")
    run.add_argument("--no-search", action="store_true",
                     help="Stop before the search stage: no engine is built.")
    run.add_argument("--scratch", default=None, help="Override $GITM_SCRATCH.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        config = load(args.config)
    except ConfigError as exc:
        print(f"gitm offline: {exc}", file=sys.stderr)
        return 2
    doc = run_pipeline(PipelineConfig(config=config, no_search=args.no_search,
                                      scratch=args.scratch))
    json.dump(doc, sys.stdout, indent=2)
    sys.stdout.write("\n")
    # Blocked stages are the expected state of the MVP today, not an error; a
    # stage that ran and raised is.
    return 1 if any(s["status"] == FAILED for s in doc["stages"]) else 0
