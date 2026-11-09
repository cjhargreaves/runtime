"""vLLM scheduler classes that take live levers (ENG-94). Imports vLLM.

Pass one at launch, with the control file in the environment::

    GITM_LIVE_LEVERS=/tmp/gitm-levers.json vllm serve MODEL \\
        --scheduler-cls gitm.serve.live_scheduler.LiveAsyncScheduler

Use ``LiveAsyncScheduler`` when async scheduling is on (vLLM's default) and
``LiveScheduler`` when it is off: naming any scheduler class turns off vLLM's
own choice between the two. Without ``GITM_LIVE_LEVERS`` both behave exactly
like the vLLM class they extend. See :mod:`gitm.serve.live_levers`.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from gitm.serve.live_levers import ENV, LiveLevers

# Under vLLM's logger so the lines land in the server log.
logger = logging.getLogger("vllm.gitm.live_scheduler")


class _LiveLeversMixin:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        path = os.environ.get(ENV)
        # Not data_parallel_rank: vLLM resets that to 0 on every rank of a
        # non-MoE DP deployment, and keeps the real rank here.
        rank = self.vllm_config.parallel_config.data_parallel_index
        self._gitm_levers = None
        if path:
            try:
                self._gitm_levers = LiveLevers(self, path, dp_rank=rank, logger=logger)
            except AttributeError as e:  # a vLLM without the fields; serve as stock
                logger.warning("gitm live levers: off, this vLLM lacks %s", e)
        if self._gitm_levers is not None:
            logger.info("gitm live levers: watching %s (dp rank %d), launch values %s",
                        path, rank, self._gitm_levers.launch)

    def schedule(self, *args: Any, **kwargs: Any) -> Any:
        if self._gitm_levers is not None:
            self._gitm_levers.poll()
        return super().schedule(*args, **kwargs)


class LiveScheduler(_LiveLeversMixin, Scheduler):
    pass


class LiveAsyncScheduler(_LiveLeversMixin, AsyncScheduler):
    pass
