"""Our design inside every SGLang engine of Miles' RL loop: an SGLang plugin that patches the
scheduler on every TP rank.

Miles starts each engine as ``python -m sglang.launch_server``. SGLang runs the entry points of
group ``sglang.srt.plugins`` as ``func()`` in each of its processes; a scheduler (TP-rank) process
runs them first thing in ``run_scheduler_process``, before it builds the ``Scheduler`` (SGLang
0.5.22 and Miles' ``sglang-miles`` branch). ``recipes/moonlight_gsm8k/sglang_plugin`` registers
``install`` without a pip install: put that directory and the repository's ``src/`` on the engine's
``PYTHONPATH``. ``install`` does nothing unless ``protocol.PATCH_ENV`` is "1", and the patches act
only on the ``custom_params`` keys of ``protocol``: they leave a request without them to SGLang,
which on an engine launched with our flags still gives it its lowest priority and the clip the
last tagged request set (``protocol``). With the switch on, it installs:

- Design 3's gate and the ``priority`` copy (``perf.replay_patch.patch_gate``; not the replay's
  length forcing).
- Design 4's reservation: a request whose ``reserve`` differs from SGLang's clip on the output a
  new request reserves (``schedule_policy.CLIP_MAX_NEW_TOKENS``, read from
  ``SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION`` once at import) sets the clip, before SGLang queues
  the request. SGLang reads the module global at each use, so the clip applies at once; the
  environment variable is set too, since ``sglang-miles`` also reads it at each call
  (``mem_cache/kv/alloc/demand.py``).
- An arrival barrier. Miles sends each sample as its own HTTP request, so a step reaches an idle
  engine over a while, and SGLang would start the first arrivals before higher-ranked ones arrive
  (the replay sent a step as one ``generate`` call). While no request runs and the head of the
  waiting queue (SGLang sorts it by priority) carries ``step`` s and ``step_n`` N, fresh requests
  are held (gate reason "arrival") until N requests tagged s have arrived, or until
  ``protocol.ARRIVAL_TIMEOUT_ENV`` seconds have passed since the first of them; a timeout is
  logged. A step is held at most once: after that, its late requests are admitted as they come.
  The rollout process must therefore have all N requests in flight at once (a client limit such
  as Miles' ``--sglang-server-concurrency`` below that makes every step wait for the timeout),
  and use a new tag for every step. While requests wait, SGLang's loop keeps polling (it receives without blocking, and skips its
  idle sleep, idle checks and new-token-ratio reset), so the timeout fires on time.
- A status in ``GET /server_info``: ``internal_states[i][protocol.STATUS_KEY]`` (``status``),
  so that the rollout process can check that the patches run and, after each step, that its
  tagged requests reached them (``tagged``, ``steps``, ``clip``): SGLang only logs a plugin that
  fails, and a request that lost its ``custom_params`` on the way is scheduled as SGLang's
  default; either way the run would quietly be the baseline.
- Optional events (``protocol.EVENTS_DIR_ENV``): TP rank 0 appends JSON lines to
  ``<dir>/engine_<host>_<port>_dp<d>_tp0.jsonl``: ``install``, ``config`` (at the first idle),
  ``reserve`` (clip changes), ``arrival`` (a step released by the barrier, with ``timeout``),
  ``start`` (requests waiting when an idle engine starts a prefill), ``retract``, and ``idle``
  (the engine is empty again after work: the counters of ``status``). They are a record only: a
  failed write (a full disk, a quota, a stale NFS handle) turns them off with a warning and
  ``events_error`` in the status, since any exception in SGLang's scheduler loop kills the engine.

The TP ranks of an engine receive the same requests in the same order and must build the same
batches. The reservation and the priorities follow the requests alone, and so does every gate
decision but the arrival timeout, which reads a clock: the ranks agree on it through a max over
the TP group (``_any_rank``), called at the same iteration on every rank. Under DP attention the
ranks queue different requests, so the barrier is off there.
"""

import contextlib
import functools
import json
import logging
import os
import re
import sys
import time
from time import monotonic

from rollout_sched.live import protocol
from rollout_sched.perf import replay_patch

logger = logging.getLogger(__name__)

_state: dict | None = None  # the patches' state, once installed in this process


def install() -> None:
    """SGLang's plugin entry point: patch this scheduler process if ``protocol.PATCH_ENV`` is
    "1"; at most once per process."""
    global _state
    if os.environ.get(protocol.PATCH_ENV) != "1" or _state is not None:
        return
    # Only scheduler processes, which load plugins from inside the scheduler module; the HTTP
    # server process loads them before it imports that module, and needs no patch.
    if "sglang.srt.managers.scheduler" not in sys.modules:
        return
    timeout = float(os.environ.get(protocol.ARRIVAL_TIMEOUT_ENV, protocol.ARRIVAL_TIMEOUT_DEFAULT))
    _state = _patch(timeout, os.environ.get(protocol.EVENTS_DIR_ENV) or None)


def counters(state: dict) -> dict:
    """SGLang's clip now, and what the patches did so far in this scheduler."""
    from sglang.srt.managers import schedule_policy

    return {"clip": schedule_policy.CLIP_MAX_NEW_TOKENS,
            "holds": state["holds"],  # runs of held prefills, whatever the reason
            "runs": dict(state["runs"]),  # the same per reason: arrival, slots, memory
            "tagged": state["tagged"],  # requests that arrived with a step tag (protocol.STEP)
            "steps": len(state["released"]),  # steps the barrier released
            "arrival_timeouts": state["arrival_timeouts"],
            "reserve_changes": state["reserve_changes"]}


def status(state: dict) -> dict:
    """What ``GET /server_info`` reports under ``protocol.STATUS_KEY``."""
    return {"installed": True, "sglang": state["sglang"], "tp_rank": state["rank"],
            "barrier": state["barrier"], "arrival_timeout": state["timeout"],
            "events": state["events"], "events_error": state["events_error"], **counters(state)}


def _any_rank(flag: bool) -> bool:
    """Whether ``flag`` holds on any TP rank of this engine: a max over the TP group's CPU
    group, so every rank must call it at the same scheduler iteration."""
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    if group.world_size == 1:
        return flag
    import torch
    import torch.distributed as dist

    t = torch.tensor([int(flag)])
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group.cpu_group)
    return bool(t.item())


def _patch(timeout: float, events_dir: str | None) -> dict:
    """Patch SGLang's classes in this process; the patches' state."""
    from sglang.srt.environ import envs
    from sglang.srt.managers import schedule_policy
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.version import __version__

    state = {"sglang": __version__, "timeout": timeout, "rank": None, "barrier": True,
             "events": None, "events_error": None, "file": None, "dirty": False, "config": False,
             "arrivals": {},  # step -> [requests arrived, monotonic time of the first]
             "released": set(), "tagged": 0, "arrival_timeouts": 0, "reserve_changes": 0}

    def log(**rec):
        state["dirty"] = True
        if state["file"] is None:
            return
        try:
            state["file"].write(json.dumps({"time": time.time(), **rec}) + "\n")
        except OSError as e:  # events are a record, never a reason to stop the engine
            f, state["file"], state["events_error"] = state["file"], None, repr(e)
            with contextlib.suppress(OSError):
                f.close()
            logger.warning("rollout_sched: events off, writing %s failed: %r", state["events"], e)

    def on_request(sched, recv_req):
        p = recv_req.sampling_params.custom_params
        if not isinstance(p, dict):
            return
        # Every TP rank handles the same requests in the same order, so the ranks change the clip
        # at the same point and keep building the same batches.
        clip, was = p.get(protocol.RESERVE), schedule_policy.CLIP_MAX_NEW_TOKENS
        if clip is not None and int(clip) != was:
            schedule_policy.CLIP_MAX_NEW_TOKENS = int(clip)
            envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.set(int(clip))
            state["reserve_changes"] += 1
            log(event="reserve", clip=int(clip), was=was)
            if state["rank"] == 0:
                logger.info("rollout_sched: reservation per new request %d -> %d tokens", was,
                            int(clip))
        step = p.get(protocol.STEP)
        if step is None:
            return
        state["tagged"] += 1  # the rollout process checks it against its plan after each step
        if step not in state["released"]:
            state["arrivals"].setdefault(step, [0, monotonic()])[0] += 1

    def idle_gate(sched) -> str:
        """The arrival barrier: "arrival" while the step at the head of the queue is incomplete."""
        head = sched.waiting_queue[0]
        step = replay_patch.custom_param(head, protocol.STEP)
        need = replay_patch.custom_param(head, protocol.STEP_N)
        if step is None or need is None or step in state["released"] or not state["barrier"]:
            return ""
        arrived, first = state["arrivals"].setdefault(step, [0, monotonic()])
        waited = monotonic() - first
        if arrived < need and not _any_rank(waited >= timeout):
            return "arrival"
        state["released"].add(step)
        del state["arrivals"][step]
        late = arrived < need
        state["arrival_timeouts"] += late
        log(event="arrival", step=step, arrived=arrived, n=need, waited=round(waited, 3),
            timeout=late)
        if late and state["rank"] == 0:
            logger.warning("rollout_sched: arrival timeout; step %s starts with %d of its %d "
                           "requests after %.1f s", step, arrived, need, waited)
        return ""

    def attach(sched) -> None:
        """Bind the patches to this process's scheduler: its rank, and rank 0's event file."""
        from sglang.srt.runtime_context import get_parallel

        par = get_parallel()
        state["rank"], state["barrier"] = par.tp_rank, not par.attn_dp_enabled
        if events_dir and par.tp_rank == 0:
            args = sched.server_args
            name = f"engine_{args.host}_{args.port}_dp{par.dp_rank or 0}_tp0"
            os.makedirs(events_dir, exist_ok=True)
            state["events"] = os.path.join(events_dir, re.sub(r"[^\w.-]", "_", name) + ".jsonl")
            state["file"] = open(state["events"], "a", buffering=1)  # noqa: SIM115
        log(event="install", sglang=state["sglang"], tp_size=par.tp_size, timeout=timeout,
            barrier=state["barrier"], clip=schedule_policy.CLIP_MAX_NEW_TOKENS)
        # Every rank logs it: proof that each runs the patches (logging is set up by now, not yet
        # when SGLang runs the plugin).
        logger.info("rollout_sched: scheduler patched (SGLang %s, TP rank %d of %d, clip %d, "
                    "arrival timeout %g s, barrier %s, events %s)", state["sglang"], par.tp_rank,
                    par.tp_size, schedule_policy.CLIP_MAX_NEW_TOKENS, timeout,
                    "on" if state["barrier"] else "off (DP attention)", state["events"])

    replay_patch.patch_gate(state, log, idle_gate=idle_gate, on_request=on_request)
    replay_patch.patch_retract(log)
    orig_init, orig_idle = Scheduler.__init__, Scheduler.on_idle
    orig_internal = Scheduler.get_internal_state

    @functools.wraps(orig_init)
    def __init__(sched, *args, **kwargs):
        orig_init(sched, *args, **kwargs)
        attach(sched)

    def on_idle(sched):
        if not state["config"] and state["file"] is not None:
            state["config"] = True
            try:
                log(event="config", **replay_patch.scheduler_config(sched, schedule_policy))
            except Exception as e:  # noqa: BLE001 (a record, never a reason to stop SGLang)
                log(event="config", error=repr(e))
        if state["dirty"] and sched.running_batch.is_empty() and len(sched.waiting_queue) == 0:
            log(event="idle", **counters(state))
            state["dirty"] = False
        return orig_idle(sched)

    def get_internal_state(sched, recv_req):
        out = orig_internal(sched, recv_req)
        out.internal_state[protocol.STATUS_KEY] = status(state)
        return out

    Scheduler.__init__ = __init__
    Scheduler.on_idle = on_idle
    Scheduler.get_internal_state = get_internal_state
    return state
