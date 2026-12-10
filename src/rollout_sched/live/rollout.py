"""The rollout process's side of a live run, free of Miles (``miles_rollout`` wires it into Miles):
per training step, plan the batch, tag its samples, prefill its prompts, and afterwards record its
response lengths and log it.

``LiveRollout`` keeps what lasts across steps: the label, the length history, the engines' KV
pools and decode CUDA-graph limits, and their plugin counters. A step runs as follows:

1. ``prepare``: check that Miles' client lets the whole step be in flight (``--sglang-server-
   concurrency`` x engines; a smaller limit admits requests first come, first served and so
   overrides the priorities), and, for every engine, that ``GET /server_info`` reports the plugin
   (``engine_patch``) and the launch settings the label needs (otherwise the run would quietly be
   SGLang's default). Then plan the step (``plan.plan_step``), check that each engine has decode
   CUDA graphs for every batch it can run in the step (Design 5), store each sample's tag in
   ``Sample.metadata[protocol.SAMPLE_TAG]`` (its engine's URL, the engine and its
   ``custom_params``) and, under ``keep=1``, prefill the step's prompts: one request per engine
   with every prompt it runs, generating nothing, at ``protocol.PROMPT_PRIORITY``. It is awaited
   before any sample is sent, so the engine's arrival barrier never sees an untagged prompt at the
   head of its queue.
2. Miles runs the step from ``LiveStep.get_samples``: the planned batch first, in
   ``StepPlan.submit_order``, then any group it pulls to replace a dropped one, straight from the
   data source. Those refills are counted in the log and run untagged, through the router, which
   on our engines is not the Baseline's treatment: SGLang gives them its lowest priority, so they
   run after every tagged request of the step on their engine (as first come, first served would
   also run them, since they arrive last) and their cache is evicted first; they reserve the
   step's reservation, and their prompts are not prefilled. The simulator has no refills.
3. ``finish``: record the returned batch in the history, as ``miles_lengths`` reads it from the
   run's rollout dumps: every group Miles returns, each sample with its ``response_length`` (a
   truncated response counts with its length, as in the trace). Groups Miles dropped are not in
   the batch, and Miles drops (and replaces) every group with an aborted sample
   (``apply_aborted_filter``). Then append the step to ``<log dir>/steps.jsonl``
   (the plan's summary, wall times, statuses, and each engine's plugin counters read back from
   ``/server_info``, with what changed in the step) and write the history to
   ``<log dir>/history.json``. Last, check from those counters that the tags reached the
   engines (``check_step``): an engine that saw none of its step's tagged requests, or whose
   reservation is not the plan's, stops the run, since its requests ran as SGLang's default.
"""

import asyncio
import hashlib
import json
import logging
import os
import secrets
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from rollout_sched.live import protocol
from rollout_sched.live.history import LiveHistory
from rollout_sched.live.plan import StepPlan, check_label, plan_step

logger = logging.getLogger(__name__)

# Our design as the slides' "Ours" runs it; the default label.
OURS = "fleet/split=dataset/cap=512/rank=1/unranked=1/gate=shadow/clip=emean/keep=1"
# Settings of the rollout process (the recipe sets them; see miles_rollout for why not CLI flags).
LABEL_ENV = "ROLLOUT_SCHED_LABEL"  # the design's label (default OURS)
LOG_DIR_ENV = "ROLLOUT_SCHED_LOG_DIR"  # where the step log and the history go (required)
# The generate function that sends each request, ``(input, url=None)`` like Miles' single_turn (the
# default; e.g. the recipe's record_routing.generate), since ours takes the flag that selects it.
GENERATE_ENV = "ROLLOUT_SCHED_GENERATE"
STEPS_LOG = "steps.jsonl"
HISTORY_FILE = "history.json"  # in the log directory, and in each checkpoint's rollout state

Get = Callable[[str], Awaitable[dict]]  # GET a URL, its JSON
Post = Callable[[str, dict], Awaitable[object]]  # POST JSON to a URL


def prompt_key(prompt: str) -> str:
    """A prompt's key as ``miles_lengths`` keys the trace: the first 12 hex digits of the sha1 of
    its text (Miles' ``Sample.prompt``, the chat-templated string its rollout dumps hold)."""
    if not isinstance(prompt, str):
        raise TypeError(f"prompt keys need text prompts (--apply-chat-template), not "
                        f"{type(prompt).__name__}")
    return hashlib.sha1(prompt.encode()).hexdigest()[:12]


def check_engine(url: str, info: dict, c: dict) -> int:
    """The KV pool (tokens) of the engine at ``url``, from its ``GET /server_info``, after checking
    that it runs the plugin with the launch settings that the parsed label ``c`` needs; raises
    otherwise, since the run would quietly be (part) SGLang's default."""
    states = info.get("internal_states") or []
    if len(states) != 1:  # the plan gives each engine one waiting queue
        raise RuntimeError(f"{url}: {len(states)} scheduler states; the live scheduler needs one "
                           "per engine (no data parallelism inside an engine)")
    status = states[0].get(protocol.STATUS_KEY) or {}
    if not status.get("installed"):
        raise RuntimeError(
            f"{url} runs stock SGLang: its /server_info has no {protocol.STATUS_KEY!r} status. "
            f"Launch the engines with {protocol.PATCH_ENV}=1 and the repository's src/ and "
            "recipes/moonlight_gsm8k/sglang_plugin on PYTHONPATH, and SGLANG_PLUGINS unset or "
            f"listing {protocol.PLUGIN_NAME!r}")
    if not status.get("barrier"):
        raise RuntimeError(f"{url}: the plugin's arrival barrier is off (DP attention)")
    # SGLang serves larger priorities first only while schedule_low_priority_values_first is off;
    # on, it would admit the lowest-ranked prompts first (Design 1 inverted)
    want = {"enable_priority_scheduling": True, "disable_priority_preemption": True,
            "schedule_low_priority_values_first": False, "max_running_requests": int(c["cap"])}
    if c["keep"] == "1":
        want["radix_eviction_policy"] = "priority"
    got = {**{k: info.get(k) for k in want},
           "max_running_requests": states[0].get("effective_max_running_requests_per_dp")}
    if got != want:
        raise RuntimeError(f"{url} is launched with {got}; the label needs {want}")
    return int(info["max_total_num_tokens"])


def decode_graph_limit(info: dict) -> int:
    """The largest decode batch that the engine with ``GET /server_info`` ``info`` runs on a CUDA
    graph (0: none), from SGLang's resolved ``cuda_graph_config`` (``bs``, the sizes it captures);
    a larger batch runs eagerly and pays the kernel launches the graphs hide (Design 5)."""
    decode = (info.get("cuda_graph_config") or {}).get("decode") or {}
    if decode.get("backend") in (None, "disabled"):
        return 0
    return int(max(decode.get("bs") or [decode.get("max_bs") or 0]))


def check_step(url: str, planned: int, clip: int | None, did: dict, status: dict) -> str | None:
    """What went wrong on the engine at ``url`` in a step that sent it ``planned`` tagged requests
    with reservation ``clip`` (None: SGLang's own), from its plugin ``status`` after the step and
    ``did``, the change of its counters in the step: the problem that makes the step SGLang's
    default there, or None; logs a warning for lesser ones."""
    if not planned:
        return None
    if not did["tagged"]:
        return (f"{url} saw none of its {planned} tagged requests: their custom_params were lost "
                "between the generate function and SGLang, so they ran as SGLang's default")
    if clip is not None and status["clip"] != clip:
        return f"{url} reserves {status['clip']} tokens per new request; the plan, {clip}"
    if did["tagged"] != planned:  # lost requests (the barrier then times out) or client retries
        logger.warning("rollout_sched: %s saw %d tagged requests of the %d planned", url,
                       did["tagged"], planned)
    if did["steps"] != 1:
        logger.warning("rollout_sched: the arrival barrier of %s released %d steps, not 1", url,
                       did["steps"])
    if did["arrival_timeouts"]:
        logger.warning("rollout_sched: %s started the step %d time(s) without all its requests "
                       "(arrival timeout)", url, did["arrival_timeouts"])
    return None


def prefill_request(prompt_ids: list[list[int]]) -> dict:
    """keep=1: one request that puts ``prompt_ids`` into an engine's radix cache, generating
    nothing, above every sample's priority, so that SGLang's priority eviction drops outputs
    before prompts (as ``perf.replay_run`` prefills a step)."""
    return {"input_ids": prompt_ids,
            "sampling_params": {"max_new_tokens": 0,
                                "custom_params": {protocol.PRIORITY: protocol.PROMPT_PRIORITY}}}


@dataclass
class LiveStep:
    """One step in flight: its plan, and the batch Miles is handed through ``get_samples``."""

    rollout_id: int
    plan: StepPlan
    urls: list[str]  # engine i's base URL, as the plan numbers the engines
    before: list[dict]  # engine i's plugin status before the step (engine_patch.status)
    batch: list[list]  # the planned groups, in batch order
    fallback: Callable[[int], list[list]]  # the data source's get_samples, for refills
    prefill_s: float  # wall time of the prompt prefill
    refills: int = 0  # groups Miles pulled after the planned batch (they run untagged, last)
    served: bool = False

    def get_samples(self, n: int) -> list[list]:
        """Miles' ``data_source(n)``: the planned batch, in submit order, at the first call; a
        later call (Miles replaces a dropped group) goes to the data source."""
        if not self.served:
            if n != len(self.batch):
                raise RuntimeError(f"Miles asked for {n} groups; the step has {len(self.batch)}")
            self.served = True
            return [self.batch[g] for g in self.plan.submit_order]
        groups = self.fallback(n)
        self.refills += len(groups)
        logger.warning("rollout_sched: step %d pulled %d more groups; they run untagged, at "
                       "SGLang's lowest priority", self.rollout_id, len(groups))
        return groups


class LiveRollout:
    """What a live rollout keeps across steps (label, length history, engines' KV pools and
    decode CUDA-graph limits), and its work before and after each step."""

    def __init__(self, label: str, log_dir: str | Path):
        c = check_label(label)
        if c is None:
            raise ValueError(f"{label} is SGLang's default: the Baseline runs Miles' own rollout")
        self.label, self.c = label, c
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.history = LiveHistory()
        self.kv: dict[str, int] = {}  # engine URL -> KV pool (tokens)
        self.graphs: dict[str, int] = {}  # engine URL -> decode_graph_limit

    async def statuses(self, urls: list[str], get: Get) -> list[dict]:
        """Each engine's plugin status, after ``check_engine``; records the engines' KV pools and
        decode CUDA-graph limits."""
        infos = await asyncio.gather(*(get(f"{u}/server_info") for u in urls))
        for u, info in zip(urls, infos, strict=True):
            self.kv[u], self.graphs[u] = check_engine(u, info, self.c), decode_graph_limit(info)
        return [info["internal_states"][0][protocol.STATUS_KEY] for info in infos]

    async def prepare(self, rollout_id: int, groups: list[list], prompt_ids: list[list[int]],
                      urls: list[str], max_new_tokens: int, concurrency: int, get: Get,
                      post: Post, fallback: Callable[[int], list[list]]) -> LiveStep:
        """Plan step ``rollout_id`` (its ``groups`` of samples in batch order, each group's prompt
        token ids, the engines' ``urls`` sorted), tag its samples and prefill its prompts."""
        n = sum(len(g) for g in groups)
        if concurrency * len(urls) < n:
            raise ValueError(f"--sglang-server-concurrency {concurrency} x {len(urls)} engines "
                             f"lets fewer than the step's {n} requests be in flight; Miles would "
                             "admit them first come, first served, overriding the priorities")
        before = await self.statuses(urls, get)
        plan = plan_step(self.label, self.history, [prompt_key(g[0].prompt) for g in groups],
                         [len(g) for g in groups], len(urls), [self.kv[u] for u in urls],
                         max_new_tokens, [len(p) for p in prompt_ids],
                         f"{rollout_id}.{secrets.token_hex(4)}")  # unique even if a step reruns
        for u, n_e in zip(urls, plan.requests, strict=True):
            if (most := min(n_e, plan.cap or n_e)) > self.graphs[u]:  # graphs=all (Design 5)
                raise RuntimeError(f"{u} runs decode CUDA graphs up to {self.graphs[u]} requests "
                                   f"and the step up to {most} at once there; launch it with "
                                   f"--cuda-graph-max-bs-decode {most} or more")
        for g, group in enumerate(groups):
            e = plan.engine[g]
            for sample, params in zip(group, plan.params[g], strict=True):
                sample.metadata = {**(sample.metadata or {}), protocol.SAMPLE_TAG: {
                    "url": urls[e], "engine": e, "custom_params": params}}
        t0 = time.perf_counter()
        await asyncio.gather(*(post(f"{urls[e]}/generate",
                                    prefill_request([prompt_ids[g] for g in gs]))
                               for e, gs in enumerate(plan.prefill) if gs))
        return LiveStep(rollout_id, plan, list(urls), before, groups, fallback,
                        time.perf_counter() - t0)

    async def finish(self, step: LiveStep, batch: list[list], rollout_s: float, get: Get,
                     **extra) -> dict:
        """Record the step's returned ``batch`` (groups of finished samples) and log it, with
        ``extra`` fields; the log record. Raises after logging if an engine ran the step as
        SGLang's default (``check_step``)."""
        statuses = await self.statuses(step.urls, get)  # also re-checks the engines
        lengths = [[int(s.response_length) for s in g] for g in batch]
        self.history.record([prompt_key(g[0].prompt) for g in batch], lengths, step.rollout_id)
        engines, errors = [], []
        for u, n_e, st, was in zip(step.urls, step.plan.requests, statuses, step.before,
                                   strict=True):
            did = {k: st[k] - was[k] for k in ("tagged", "steps", "arrival_timeouts")}
            engines.append({"url": u, **st, "in_step": {"planned": n_e, **did}})
            if problem := check_step(u, n_e, step.plan.clip, did, st):
                errors.append(problem)
        flat = [x for ls in lengths for x in ls]
        rec = {"rollout_id": step.rollout_id, "time": time.time(), **step.plan.summary(),
               "prefill_s": round(step.prefill_s, 3), "rollout_s": round(rollout_s, 3),
               "refill_groups": step.refills, "samples": len(flat),
               "mean_length": sum(flat) / len(flat),
               "status": dict(Counter(getattr(s.status, "value", str(s.status))
                                      for g in batch for s in g)),
               "engines": engines, **({"errors": errors} if errors else {}), **extra}
        self._write(rec)
        if errors:
            raise RuntimeError(f"rollout_sched: step {step.rollout_id} ran as SGLang's default "
                               f"on some engines: {'; '.join(errors)}")
        return rec

    def _write(self, rec: dict) -> None:
        """Append a step's record to the log, and write the history next to it (a few ms)."""
        with open(self.log_dir / STEPS_LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
        self.save(self.log_dir / HISTORY_FILE)

    def save(self, path: Path) -> None:
        """Write the history to ``path`` atomically (a crash never leaves half a file)."""
        tmp = path.with_name(path.name + ".tmp")
        self.history.save(tmp)
        os.replace(tmp, path)
