"""Patches of SGLang 0.5.22's scheduler process for replaying RL rollouts (``replay_run``).

``engine_trace.traced_run_scheduler_process`` installs them on every TP rank when ``EVENTS_ENV``
is set. A request is scheduled differently only through fields of its ``custom_params``, so a
request without them (the ``default`` policy) runs exactly as on stock SGLang:

- ``priority``: the request's priority for ``--enable-priority-scheduling`` and
  ``--retraction-policy priority``. SGLang takes one priority per ``generate`` call, and a step
  must be sent as one call so that the scheduler receives all of it at once.
- ``floor``: Design 3, the smallest batch worth a prefill (``shadow.Shadow``'s floor).
  ``--min-free-slots-delay`` holds a prefill until that many request slots are free, which
  covers admission limited by the cap. When KV memory limits it, SGLang admits whatever fits,
  often one or two requests per prefill. The gate holds a prefill, while requests run and no
  chunked prefill is in flight, until ``min(floor, waiting)`` slots are free and that many of
  the waiting requests fit SGLang's own admission budget (asked of a second ``PrefillAdder``
  whose locks are then released). It holds only when memory cuts the batch short, not the
  chunk or prefill-token limits, as in ``Shadow``. Unlike SGLang after its own admission runs
  out of memory, a memory hold does not mark the batch full: the gate asks again at the next
  iteration, since SGLang's reservation for running requests shrinks every decode step. A
  quick bound on SGLang's remaining budget skips the second ``PrefillAdder`` while the floor
  cannot fit. Retracted requests are never held: while the
  gate holds, SGLang still admits the retracted requests at the head of its queue (priority
  order puts them there) and stops at the first fresh one, as ``sim.Rollout`` re-offers
  retracted requests whatever the scheduler holds.
- ``target``: ``length_force.ForceLength`` runs on the logits in place.

The gate with the priority copy (``patch_gate``) and the retraction log (``patch_retract``) are
shared with the SGLang plugin that runs our design in the RL loop (``live.engine_patch``).

Event log (JSON lines, TP rank 0): ``config`` (the scheduler's settings as SGLang resolved them,
at the first idle), ``start`` (requests waiting when a prefill starts with none running: a step
must be queued whole by then), ``retract`` (requests retracted, requests kept) and ``idle`` (the
engine went idle after work; the step trace is flushed by then, and ``holds`` counts the times the
gate started to hold fresh requests back, a run of held iterations once).
"""

import json
import time
from collections.abc import Callable

EVENTS_ENV = "ROLLOUT_SCHED_REPLAY_EVENTS"

Log = Callable[..., None]  # log(event=..., **fields): records one event


def custom_param(req, key):
    p = req.sampling_params.custom_params
    return p.get(key) if isinstance(p, dict) else None


def fits(sched, adder, reqs, truncation_align_size) -> tuple[int, bool]:
    """How many of ``reqs`` (a prefix of the waiting queue) SGLang would admit now, and whether
    memory stopped it: asks a second ``PrefillAdder`` like ``adder``, then releases its locks."""
    from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder

    probe = PrefillAdder(*adder.init_args, **adder.init_kwargs)
    res = AddReqResult.CONTINUE
    try:
        for req in reqs:
            req.init_next_round_input(sched.tree_cache)
            res = PrefillAdder.add_one_req(probe, req, has_chunked_req=False,
                                           truncation_align_size=truncation_align_size)
            if res != AddReqResult.CONTINUE:
                break
    finally:
        for req in probe.can_run_list:
            sched.tree_cache.unlock(req.lock)
            req.lock, req.extend_end = None, None
    return len(probe.can_run_list), res == AddReqResult.NO_TOKEN


def patch_gate(state: dict, log: Log, *, idle_gate: Callable[[object], str] | None = None,
               on_request: Callable[[object, object], None] | None = None) -> None:
    """Patch SGLang's ``Scheduler`` class: Design 3's gate (``GatedAdder``, returned by
    ``get_prefill_adder_class``) and the ``priority`` copy (in ``handle_generate_request``).

    ``state`` gets the gate's counters: ``holds`` (runs of held prefills, a run of held
    iterations once), ``runs`` (the same per reason) and ``held`` (the reason of the current run,
    or ""). ``idle_gate(scheduler)`` says why to hold the fresh requests of an engine with none
    running ("" admits them; without it, such an engine is never held). ``on_request(scheduler,
    recv_req)`` sees every generate request, after the priority copy, before SGLang queues it.
    """
    from sglang.srt.managers import schedule_policy
    from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
    from sglang.srt.managers.scheduler import Scheduler

    state.update(holds=0, runs={}, held="")

    def hold(sched, adder, truncation_align_size) -> str:
        """Why the gate holds this prefill's fresh requests ("slots", "memory", or what
        ``idle_gate`` says), or ""."""
        waiting, running = sched.waiting_queue, adder.running_batch
        if running is None or running.is_empty():
            why = idle_gate(sched) if idle_gate is not None else ""
            if not why:
                log(event="start", waiting=len(waiting))
            return why
        floor = custom_param(waiting[0], "floor") if waiting else None
        if floor is None:
            return ""
        want = min(int(floor), len(waiting))
        if sched.get_num_allocatable_reqs(len(running.reqs), running_batch=running) < want:
            return "slots"
        budget = getattr(adder, "rem_total_tokens", None)  # SGLang's remaining KV budget
        if budget is not None:
            each = min(waiting[0].sampling_params.max_new_tokens,
                       schedule_policy.CLIP_MAX_NEW_TOKENS)  # the least a new request reserves
            if budget < want * each:
                return "memory"
        n, out_of_memory = fits(sched, adder, waiting[:want], truncation_align_size)
        return "memory" if n < want and out_of_memory else ""

    class GatedAdder(PrefillAdder):
        scheduler = None

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.init_args, self.init_kwargs = args, kwargs
            self.gate = None  # decided at the first request: "" (admit) or why it holds

        def add_one_req(self, req, has_chunked_req, truncation_align_size):
            if self.gate is None:  # decide once, before the first request of this prefill
                self.gate = ""
                if not has_chunked_req and not self.can_run_list:
                    self.gate = hold(GatedAdder.scheduler, self, truncation_align_size)
                    if self.gate and self.gate != state["held"]:
                        state["runs"][self.gate] = state["runs"].get(self.gate, 0) + 1
                    state["holds"] += bool(self.gate) and not state["held"]
                    state["held"] = self.gate
            if self.gate and not req.is_retracted:
                return AddReqResult.OTHER  # admits no fresh request; asks again next iteration
            return super().add_one_req(req, has_chunked_req, truncation_align_size)

    def get_prefill_adder_class(sched):
        GatedAdder.scheduler = sched
        return GatedAdder

    orig_handle = Scheduler.handle_generate_request

    def handle_generate_request(sched, recv_req, **kwargs):
        p = recv_req.sampling_params.custom_params
        if isinstance(p, dict) and p.get("priority") is not None:
            recv_req.priority = int(p["priority"])
        if on_request is not None:
            on_request(sched, recv_req)
        return orig_handle(sched, recv_req, **kwargs)

    Scheduler.get_prefill_adder_class = get_prefill_adder_class
    Scheduler.handle_generate_request = handle_generate_request


def patch_retract(log: Log) -> None:
    """Log every retraction of decoding requests: ``retract`` (requests retracted, kept)."""
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    orig_retract = ScheduleBatch.retract_decode

    def retract_decode(batch, *args, **kwargs):
        out = orig_retract(batch, *args, **kwargs)
        log(event="retract", n=len(out[0]), kept=len(batch.reqs))
        return out

    ScheduleBatch.retract_decode = retract_decode


def install(events_path: str | None) -> dict:
    """Patch SGLang in this process; the counters of the patches (``holds``, ...)."""
    from sglang.srt.managers import schedule_policy
    from sglang.srt.managers.scheduler import Scheduler

    from rollout_sched.perf import engine_trace, length_force

    length_force.install_inplace()
    f = open(events_path, "a", buffering=1) if events_path else None  # noqa: SIM115
    state = {"dirty": False, "config": False}

    def log(**rec):
        state["dirty"] = True
        if f is not None:
            f.write(json.dumps({"wall": time.perf_counter(), **rec}) + "\n")

    patch_gate(state, log)
    patch_retract(log)
    orig_idle = Scheduler.on_idle

    def on_idle(sched):
        if not state["config"]:
            state["config"] = True
            try:
                log(event="config", **scheduler_config(sched, schedule_policy))
            except Exception as e:  # noqa: BLE001 (a record, never a reason to stop SGLang)
                log(event="config", error=repr(e))
        if engine_trace.flush_trace() or state["dirty"]:
            log(event="idle", holds=state["holds"])
            state["dirty"] = False
        return orig_idle(sched)

    Scheduler.on_idle = on_idle
    return state


def scheduler_config(sched, schedule_policy) -> dict:
    """The scheduler's settings as SGLang resolved them."""
    from sglang.srt.runtime_context import get_schedule

    out = {"max_total_num_tokens": sched.max_total_num_tokens,
           "max_running_requests": sched.max_running_requests,
           "chunked_prefill_size": sched.chunked_prefill_size,
           "page_size": sched.page_size,
           "clip_max_new_tokens": schedule_policy.CLIP_MAX_NEW_TOKENS,
           "enable_priority_scheduling": sched.enable_priority_scheduling,
           "priority_preemption": sched.enable_priority_preemption,
           "retraction_policy": get_schedule().retraction_policy,
           "schedule_policy": get_schedule().schedule_policy,
           "radix_eviction_policy": getattr(sched.server_args, "radix_eviction_policy", None),
           "overlap": bool(getattr(sched, "enable_overlap", False))}
    tracker = sched.new_token_ratio_tracker
    out["new_token_ratio"] = [tracker.init, tracker.min, tracker.decay]
    runner = getattr(sched.tp_worker.model_runner, "decode_cuda_graph_runner", None)
    out["decode_graph_bs"] = [int(b) for b in getattr(runner, "capture_bs", None) or []]
    return out
