"""SGLang Engine with a per-step trace recorded inside the scheduler process.

Every forward step appends one JSON line with:
- ``mode``, ``prefix`` and ``extend`` per request (decode: prefix = seq_len - 1),
  and ``rids`` (request ids, in the same order),
- ``wall_launch`` (time.perf_counter() when the scheduler launched the step;
  CLOCK_MONOTONIC, so comparable with the parent process),
- ``gpu_start``/``gpu_fwd_end``/``gpu_sample_start``/``gpu_sample_end`` in ms
  since a reference CUDA event, taken on the stream the step ran on,
- ``graph``: whether the forward replayed a CUDA graph.

Records are written when their GPU events complete and flushed whenever the engine goes idle.
Use ``TracedEngine(trace_path=..., **server_args)`` in place of ``sglang.Engine``. With
``replay_patch.EVENTS_ENV`` set, the scheduler process also gets the patches of
``replay_patch`` (on every TP rank, so that the ranks schedule alike).
"""

import json
import os
import time

from sglang.srt.entrypoints.engine import Engine
from sglang.srt.managers.scheduler import run_scheduler_process

TRACE_ENV = "ROLLOUT_SCHED_STEP_TRACE"


class _StepTracer:
    def __init__(self, path: str):
        import torch

        self.torch = torch
        self.f = open(path, "a", buffering=1 << 16)  # noqa: SIM115 (lives with the process)
        self.ref = None  # created at the first step, once the process has its device
        self.pending = []  # records waiting for their GPU events to complete
        self.by_batch = {}  # id(forward_batch) -> record, until sampled
        self.dirty = False  # records since the last flush

    def _event(self):
        e = self.torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def begin(self, fb) -> dict:
        if self.ref is None:
            self.ref = self._event()
        mode = fb.forward_mode
        if mode.is_decode():
            seq = fb.seq_lens_cpu.tolist()
            prefix, extend = [s - 1 for s in seq], [1] * len(seq)
        else:
            prefix, extend = list(fb.extend_prefix_lens_cpu), list(fb.extend_seq_lens_cpu)
        rec = {
            "mode": "decode" if mode.is_decode() else "extend",
            "forward_mode": mode.name,
            "prefix": [int(x) for x in prefix],
            "extend": [int(x) for x in extend],
            "rids": list(fb.rids) if fb.rids is not None else None,
            "wall_launch": time.perf_counter(),
            "_e": {"start": self._event()},
        }
        self.by_batch[id(fb)] = rec
        self.dirty = True
        return rec

    def drain(self, force: bool = False):
        if force:
            self.torch.cuda.synchronize()
        keep = []
        for rec in self.pending:
            ev = rec["_e"]
            last = ev.get("sample_end", ev.get("fwd_end"))
            if force or (last is not None and last.query()):
                for k, e in ev.items():
                    rec[f"gpu_{k}"] = self.ref.elapsed_time(e)
                del rec["_e"]
                self.f.write(json.dumps(rec) + "\n")
            else:
                keep.append(rec)
        self.pending = keep
        if force:
            self.f.flush()
            self.dirty = False

    def flush_if_dirty(self) -> bool:
        """Write and flush every record (waiting for the GPU) if there are new ones."""
        if not self.dirty:
            return False
        self.drain(force=True)
        return True

    def install(self):
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.model_executor.model_runner import ModelRunner

        tracer = self
        orig_forward, orig_sample = ModelRunner.forward, ModelRunner.sample
        orig_idle = Scheduler.on_idle

        def forward(mr, forward_batch, *args, **kwargs):
            tracer.drain()
            rec = tracer.begin(forward_batch)
            out = orig_forward(mr, forward_batch, *args, **kwargs)
            rec["_e"]["fwd_end"] = tracer._event()
            rec["wall_launched"] = time.perf_counter()
            rec["graph"] = bool(out.can_run_graph)
            tracer.pending.append(rec)
            return out

        def sample(mr, logits_output, forward_batch):
            rec = tracer.by_batch.pop(id(forward_batch), None)
            if rec is not None:
                rec["_e"]["sample_start"] = tracer._event()
            out = orig_sample(mr, logits_output, forward_batch)
            if rec is not None:
                rec["_e"]["sample_end"] = tracer._event()
            return out

        def on_idle(sched):
            tracer.flush_if_dirty()
            return orig_idle(sched)

        ModelRunner.forward = forward
        ModelRunner.sample = sample
        Scheduler.on_idle = on_idle


_tracer = None


def flush_trace() -> bool:
    """Flush the trace of this scheduler process; whether there was anything new."""
    return _tracer.flush_if_dirty() if _tracer is not None else False


def traced_run_scheduler_process(*args, **kwargs):
    global _tracer
    path = os.environ.get(TRACE_ENV)
    # (server_args, port_args, gpu_id, tp_rank, ...): under TP only rank 0 traces;
    # the ranks run the same steps in lockstep.
    tp_rank = kwargs.get("tp_rank", args[3] if len(args) > 3 else 0)
    if path and tp_rank == 0:
        _tracer = _StepTracer(path)
        _tracer.install()
    from rollout_sched.perf import replay_patch

    events = os.environ.get(replay_patch.EVENTS_ENV)
    if events:
        replay_patch.install(events if tp_rank == 0 else None)
    return run_scheduler_process(*args, **kwargs)


class TracedEngine(Engine):
    run_scheduler_process_func = staticmethod(traced_run_scheduler_process)

    def __init__(self, trace_path: str, **kwargs):
        os.environ[TRACE_ENV] = str(trace_path)
        super().__init__(**kwargs)
