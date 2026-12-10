"""GPU smoke test of the live scheduler (``docs/live_scheduler.md``), to run once on one idle GPU
before the first end-to-end run: one SGLang engine launched as Miles launches it with the
recipe's ``--rollout-scheduler`` on, three rollout steps played through the live code path, one
step of Baseline requests, and checks from ``/server_info``, the engine's events and the
responses that each design part acted::

    source scripts/gpu_env.sh
    scripts/run_on_idle_gpu.sh "0 1" "$PY" -m rollout_sched.live.smoke \\
        --out-dir data/live_smoke/$(hostname)

It writes ``server.log``, ``rollout_sched/`` (the step log, the length history and the engine's
events, laid out as in a live run) and ``smoke.json`` (checks and steps) to ``--out-dir``, prints
one line per check and exits 1 if one fails. ``--dry-run`` prints the server command and
environment, has SGLang's own parser read the command, and starts nothing.

The engine (``server_command``, ``server_env``) gets the server args Miles passes every engine
(``miles/backends/sglang_utils/sglang_engine.py`` at 863ec92c28: no warm-up, metrics, ...; no
prefill CUDA graphs, as under ``--colocate``), Miles' engine environment
(``miles/ray/specs/inference.py``) and what the recipe's switch adds: the label's SGLang flags
and the plugin's environment (``src/`` and the dist-info directory on ``PYTHONPATH``,
``ROLLOUT_SCHED_PATCH=1``, the events directory; ``SGLANG_PLUGINS`` untouched unless set). Two
settings are the smoke test's own: one GPU, so TP 1 (the TP ranks' agreement on the arrival
timeout is not exercised), and ``--max-total-tokens`` (``--kv``), a pool too small for a step
at once, so that the admission order and the gate of Batched admission (Design 3) matter.

The workload is a dataset of 2 x ``--groups`` chat prompts that ask for answers from a few tokens
to past ``--max-new-tokens``, ``--samples`` samples each, shuffled per epoch as Miles' data source
shuffles (``random.seed(rollout_seed + epoch)``). Steps 0 and 1 are epoch 1: step 0 reserves
SGLang's stock 4,096 tokens per new request, step 1 the mean length of step 0. Step 2 opens epoch
2, ranked by epoch 1's lengths and reserving their mean. Each step runs ``LiveRollout.prepare``
(engine check, ``plan_step``, tags, the prompt prefill of Keep prompts, Design 6), sends every
sample as its own request straight to the engine with Miles' payload plus its tag's
``custom_params`` (``miles_rollout.generate``), records the lengths with ``LiveRollout.finish``,
and flushes the engine's cache as Miles does before it offloads the KV cache (``--offload`` also
releases and resumes the KV cache and CUDA graphs, with ``--enable-memory-saver``). The requests
go lowest priority first, ``--stagger`` seconds apart: without the arrival barrier, the engine
would start the lowest-ranked ones. The other half of epoch 2 then runs as Baseline requests,
Miles' payload without ``custom_params`` (on this engine they still get SGLang's lowest priority
and the last step's reservation: the engine is launched for our design, not as the Baseline's).

Checks (``checks``): the plugin runs in the scheduler; the barrier released each step with all of
it waiting; SGLang's reservation followed the plan; the gate held for memory at least once;
first tokens came in priority order, over several prefills; every sample found its prompt in
the cache; epoch 2 was ranked; Baseline requests changed none of the plugin's state (none counted
as tagged) and were not held for arrivals. ``LiveRollout.finish`` also checks, after each tagged
step, that the engine saw all of its tagged requests at the planned reservation.
"""

import argparse
import asyncio
import itertools
import json
import math
import os
import random
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from rollout_sched.live import protocol
from rollout_sched.live.plan import check_label
from rollout_sched.live.rollout import OURS, LiveRollout

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src"
PLUGIN_DIR = REPO / "recipes/moonlight_gsm8k/sglang_plugin"  # the dist-info that registers the plugin
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # in a local HF cache (scripts/gpu_env.sh sets HF_HOME)
HOST = "127.0.0.1"
SEED = 42  # the run's engine 0 random seed, and Miles' default --rollout-seed (the shuffle)
TAGGED = 3  # steps run by the live scheduler: two of epoch 1, the first of epoch 2
PATCHED = "rollout_sched: scheduler patched"  # engine_patch's INFO line on every TP rank
# Two first tokens of one prefill are stamped microseconds apart, in admission order (SGLang's
# loop over the batch); two prefills are at least a forward pass apart, milliseconds.
ORDER_TOL = 1e-3
READY_POLL_S = 2.0  # how often to ask a starting engine whether it is up
STOP_WAIT_S = 30.0  # how long a stopping engine gets before it is killed
FLUSH_TRIES = 60  # Miles retries /flush_cache 60 times, a second apart, until the engine is idle
STATUS = {"stop": "completed", "length": "truncated"}  # Miles' Sample.Status per finish reason

# Miles' engine environment (compute_inference_engine_env_vars, miles/ray/specs/inference.py at
# 863ec92c28; each value overridable from the environment, as there), for one GPU.
MILES_ENGINE_ENV = {
    "NVSHMEM_DISABLE_NCCL": "1", "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "false",
    "SGLANG_DG_CACHE_DIR_PER_PROCESS": "1", "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "false",
    "SGLANG_MEMORY_SAVER_CUDA_GRAPH": "true", "SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2": "1",
    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT": "true",
    "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
    "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "false", "SGLANG_TIMEOUT_KEEP_ALIVE": "60",
    "SGLANG_EXPOSE_OWN_ENV_VARS": "1"}
MILES_FORCED_ENV = {"SGLANG_RETURN_ORIGINAL_LOGPROB": "0"}  # Miles sets it whatever the environment

# Questions whose answers run from a few tokens to past the response limit, so that lengths differ
# by prompt (the ranking has something to find) and requests finish one at a time.
STYLES = ("What is {a} + {b}? Reply with the number only.",
          "What is {a} x {b}? Answer in one sentence.",
          ("A farmer has {a} sheep, buys {b} more and then sells a third of them. How many sheep "
           "are left? Solve it step by step."),
          ("Explain in detail how to multiply {a} by {b} by hand, with every intermediate step, "
           "and then check the result in a second way."))


def questions(n: int) -> list[str]:
    return [STYLES[i % len(STYLES)].format(a=17 + 13 * i, b=6 + 7 * i) for i in range(n)]


def epoch_order(n: int, epoch: int) -> list[int]:
    """The dataset's order in ``epoch`` (0-based), as Miles' ``Dataset.shuffle`` makes it."""
    perm = list(range(n))
    random.Random(SEED + epoch).shuffle(perm)
    return perm


def miles_payload(input_ids: list[int], max_new_tokens: int,
                  custom_params: dict | None = None) -> dict:
    """The ``/generate`` body Miles sends for one sample under the recipe (``compute_request_payload``
    with ``compute_sampling_params``: --rollout-temperature 1, Miles' other defaults); a tagged
    sample also carries its ``custom_params`` (``miles_rollout.generate``)."""
    params = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "max_new_tokens": max_new_tokens,
              "stop": None, "stop_token_ids": None, "skip_special_tokens": False,
              "no_stop_trim": True, "spaces_between_special_tokens": False}
    if custom_params is not None:
        params["custom_params"] = custom_params
    return {"input_ids": input_ids, "sampling_params": params, "return_logprob": True,
            "return_routed_experts": False, "return_indexer_topk": False}


def server_command(model: str, port: int, c: dict, n_requests: int, kv: int,
                   offload: bool) -> list[str]:
    """``python -m sglang.launch_server`` as Miles runs it for one engine of the parsed label
    ``c`` (``plan.check_label``) whose steps have ``n_requests`` requests, with a KV pool of
    ``kv`` tokens."""
    cap = int(c["cap"])
    return [sys.executable, "-m", "sglang.launch_server",
            # what Miles passes every engine (sglang_engine._compute_server_args), on one GPU
            "--model-path", model, "--trust-remote-code", "--random-seed", str(SEED),
            "--host", HOST, "--port", str(port), "--tp-size", "1", "--skip-server-warmup",
            "--enable-draft-weights-cpu-backup", "--enable-metrics",
            "--cuda-graph-backend-prefill", "disabled",  # --colocate (miles/utils/arguments.py)
            *(["--enable-memory-saver"] if offload else []),  # --offload-rollout (--colocate)
            # what the recipe's --rollout-scheduler adds (_scheduler_args)
            "--enable-priority-scheduling", "--disable-priority-preemption",
            "--max-running-requests", str(cap),
            "--cuda-graph-max-bs-decode", str(min(cap, n_requests)),
            *(["--radix-eviction-policy", "priority"] if c["keep"] == "1" else []),
            # the smoke test's own
            "--max-total-tokens", str(kv)]


def server_env(events_dir: Path) -> dict[str, str]:
    """What the engine's environment adds to this process's: Miles' engine environment and the
    recipe's switch (``_scheduler_env``), which passes any other ``ROLLOUT_SCHED_*`` through (e.g.
    the arrival timeout) and extends ``SGLANG_PLUGINS`` only when it is set."""
    env = {k: os.environ.get(k, v) for k, v in MILES_ENGINE_ENV.items()} | MILES_FORCED_ENV
    env |= {k: v for k, v in os.environ.items() if k.startswith("ROLLOUT_SCHED_")}
    env |= {protocol.PATCH_ENV: "1", protocol.EVENTS_DIR_ENV: str(events_dir),
            "PYTHONPATH": os.pathsep.join(filter(None, [str(SRC), str(PLUGIN_DIR),
                                                        os.environ.get("PYTHONPATH")]))}
    if plugins := os.environ.get("SGLANG_PLUGINS"):
        env["SGLANG_PLUGINS"] = f"{plugins},{protocol.PLUGIN_NAME}"
    return env


def sglang_parse(argv: list[str]) -> argparse.Namespace:
    """``argv`` (the server's arguments) as SGLang's own parser reads them; no GPU needed."""
    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    return parser.parse_args(argv)


def read_events(path: str | Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x]


def released(events: list[dict], tag: str) -> tuple[dict | None, dict | None]:
    """The barrier's ``arrival`` event of step ``tag``, and the ``start`` event of the prefill
    that followed it."""
    for i, e in enumerate(events):
        if e["event"] == "arrival" and e.get("step") == tag:
            return e, next((f for f in events[i + 1:] if f["event"] == "start"), None)
    return None, None


def admission_order(priority: list[int], first_token: list[float]) -> tuple[int, int]:
    """How SGLang admitted one engine's step, from each request's priority and first-token time:
    the requests that got their first token more than ``ORDER_TOL`` before a request of higher
    priority (0 when it admitted in priority order), and the prefills the first tokens came from
    (groups of first tokens more than ``ORDER_TOL`` apart)."""
    out_of_order, latest = 0, -math.inf
    for _, t in sorted(zip(priority, first_token, strict=True), key=lambda pt: -pt[0]):
        out_of_order += t < latest - ORDER_TOL
        latest = max(latest, t)
    times = sorted(first_token)
    return out_of_order, 1 + sum(b - a > ORDER_TOL for a, b in itertools.pairwise(times))


def first_token(out: dict) -> float | None:
    """When a response's first token came (s since the epoch), from the time stats SGLang adds
    to ``meta_info`` under ``--enable-metrics``: the scheduler's prefill end."""
    meta = out["meta_info"]
    if "request_received_ts" not in meta or "first_token_latency" not in meta:
        return None
    return meta["request_received_ts"] + meta["first_token_latency"]


def finished(out: dict) -> tuple[int, str]:
    """A response's length and Miles' status for it; an aborted request stops the test."""
    meta = out["meta_info"]
    kind = (meta.get("finish_reason") or {}).get("type")
    if kind not in STATUS:
        raise RuntimeError(f"a request ended with {meta.get('finish_reason')}")
    return int(meta["completion_tokens"]), STATUS[kind]


def checks(report: dict, events: list[dict], log: str, c: dict) -> list[dict]:
    """The smoke test's verdicts on a run (``play``'s report, the engine's events, the server's
    log) of the parsed label ``c``: one record per check, ``ok`` and what it saw."""
    n, steps = report["requests"], report["steps"]
    final = steps[-1]["engine"]  # the plugin's status after the last tagged step
    out = []

    def check(name: str, ok, detail: str) -> None:
        out.append({"check": name, "ok": bool(ok), "detail": detail})

    st = report["start"]
    check("plugin installed", st.get("installed") and st.get("tp_rank") == 0 and st.get("barrier")
          and PATCHED in log and any(e["event"] == "install" for e in events),
          f"SGLang {st.get('sglang')}, TP rank {st.get('tp_rank')}, barrier {st.get('barrier')}, "
          f"events {st.get('events')}, log line {'found' if PATCHED in log else 'missing'}")

    seen = [(s["tag"], *released(events, s["tag"])) for s in steps]
    whole = all(a is not None and b is not None and a["arrived"] == a["n"] == n
                and not a["timeout"] and b["waiting"] == n for _, a, b in seen)
    held = final["runs"].get("arrival", 0)
    check("arrival barrier", whole and held >= len(steps) and final["steps"] == len(steps)
          and final["arrival_timeouts"] == 0,
          "; ".join(f"{t}: {a and a['arrived']} of {a and a['n']} arrived in {a and a['waited']} s, "
                    f"{b and b['waiting']} waiting at the first prefill" for t, a, b in seen)
          + f"; held {held} times, released {final['steps']} steps, "
          f"{final['arrival_timeouts']} timeouts (want all {n} waiting)")

    if c["clip"] == "emean":
        check("mean-length reservation", final["reserve_changes"] >= 1
              and all(s["engine"]["clip"] == s["clip"] for s in steps),
              ", ".join(f"{s['tag']}: planned {s['clip']}, SGLang {s['engine']['clip']}"
                        for s in steps) + f"; {final['reserve_changes']} changes")
    else:
        check("mean-length reservation", True, f"clip={c['clip']}: SGLang's own reservation")

    if c["gate"] == "shadow":
        check("batched admission", final["runs"].get("memory", 0) >= 1,
              f"holds per reason {final['runs']}, floors {[s['floor'] for s in steps]}"
              + ("" if final["runs"].get("memory", 0) else " (no hold for memory: lower --kv)"))
    else:
        check("batched admission", True, f"gate={c['gate']}: SGLang's own admission")

    if any(t is None for s in steps for t in s["first_token"]):
        check("admission order", False, "responses carry no first-token times (--enable-metrics)")
    else:
        orders = [admission_order(s["priority"], s["first_token"]) for s in steps]
        several = any(p > 1 for _, p in orders)
        check("admission order", all(o == 0 for o, _ in orders) and several,
              ", ".join(f"{s['tag']}: {p} prefills, {o} requests ahead of a higher priority"
                        for s, (o, p) in zip(steps, orders, strict=True))
              + ("" if several else " (one prefill per step: lower --kv)"))

    if c["keep"] == "1":  # SGLang computes a prompt's last token again, whatever it caches
        missed = [sum(not k or k < p - 1 for p, k in zip(s["prompt_tokens"], s["cached_tokens"],
                                                         strict=True)) for s in steps]
        check("keep prompts", not any(missed),
              ", ".join(f"{s['tag']}: {m} of {n} requests prefilled their prompt again"
                        for s, m in zip(steps, missed, strict=True)))
    else:
        check("keep prompts", True, "keep=0: no prompt prefill")

    epochs = [s["epoch"] for s in steps]
    check("ranking", epochs == [1, 1, 2] and steps[0]["ranked"] == steps[1]["ranked"] == 0
          and steps[2]["ranked"] == steps[2]["groups"],
          ", ".join(f"{s['tag']}: epoch {s['epoch']}, {s['ranked']} of {s['groups']} groups ranked"
                    for s in steps))

    b = report["baseline"]
    changed = {k: [b["before"][k], b["after"][k]]
               for k in ("clip", "holds", "runs", "tagged", "steps", "arrival_timeouts",
                         "reserve_changes") if b["before"][k] != b["after"][k]}
    later = events[b["events_from"]:]
    acted = [e["event"] for e in later if e["event"] in ("arrival", "reserve")]
    start = next((e for e in later if e["event"] == "start"), None)
    check("baseline untouched", not changed and not acted and start is not None
          and start["waiting"] < n,
          f"plugin state changed: {changed or 'none'}; plugin events: {acted or 'none'}; first "
          f"prefill with {start and start['waiting']} of {n} waiting (stock: the first arrivals)")
    return out


async def send(client, reqs: list[tuple[str, dict]], stagger: float) -> tuple[list[dict], float]:
    """POST each (url, body) as its own request, ``stagger`` s after the one before, all in
    flight at once; the responses in order, and the wall time."""

    async def one(i: int, url: str, body: dict) -> dict:
        await asyncio.sleep(i * stagger)
        r = await client.post(url, json=body)
        r.raise_for_status()
        return r.json()

    t0 = time.perf_counter()
    outs = await asyncio.gather(*(one(i, u, b) for i, (u, b) in enumerate(reqs)))
    return list(outs), time.perf_counter() - t0


async def between_steps(client, url: str, offload: bool) -> None:
    """What Miles' colocated loop does to an engine after a rollout: flush its cache (retried
    until the engine is idle) and, with ``offload``, release and resume its CUDA graphs and KV
    cache (--offload-rollout-level kv_cache)."""
    for _ in range(FLUSH_TRIES):
        if (await client.get(f"{url}/flush_cache")).status_code == 200:
            break
        await asyncio.sleep(1)
    else:
        raise TimeoutError(f"{url}/flush_cache: the engine never went idle")
    if offload:
        for path, tags in (("release_memory_occupation", ["cuda_graph", "kv_cache"]),
                           ("resume_memory_occupation", ["kv_cache", "cuda_graph"])):
            (await client.post(f"{url}/{path}", json={"tags": tags})).raise_for_status()


async def play(args, url: str, out: Path) -> dict:
    """Run the steps on the engine at ``url``; the report ``checks`` reads."""
    import httpx
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path)
    texts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                     add_generation_prompt=True)
             for q in questions(2 * args.groups)]
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    batches = [order[h * args.groups:(h + 1) * args.groups]
               for order in (epoch_order(len(texts), e) for e in range(2)) for h in range(2)]
    n = args.groups * args.samples
    live = LiveRollout(args.label, out / "rollout_sched")
    async with httpx.AsyncClient(timeout=None, limits=httpx.Limits(max_connections=n)) as client:

        async def get(u: str) -> dict:
            r = await client.get(u)
            r.raise_for_status()
            return r.json()

        async def post(u: str, body: dict) -> dict:
            r = await client.post(u, json=body)
            r.raise_for_status()
            return r.json()

        start = (await live.statuses([url], get))[0]
        steps = []
        for rollout_id, batch in enumerate(batches[:TAGGED]):
            groups = [[SimpleNamespace(prompt=texts[i], metadata={}, response_length=0, status="")
                       for _ in range(args.samples)] for i in batch]
            step = await live.prepare(rollout_id, groups, [ids[i] for i in batch], [url],
                                      args.max_new_tokens, n, get, post, lambda k: [])
            sent = sorted(((i, s) for i, g in zip(batch, groups, strict=True) for s in g),
                          key=lambda x: x[1].metadata[protocol.SAMPLE_TAG]["custom_params"][
                              protocol.PRIORITY])
            tags = [s.metadata[protocol.SAMPLE_TAG] for _, s in sent]
            outs, wall = await send(client, [
                (f"{t['url']}/generate", miles_payload(ids[i], args.max_new_tokens,
                                                       t["custom_params"]))
                for (i, _), t in zip(sent, tags, strict=True)], args.stagger)
            for (_, s), o in zip(sent, outs, strict=True):
                s.response_length, s.status = finished(o)
            rec = await live.finish(step, groups, wall, get)
            steps.append({"tag": step.plan.step, "epoch": rec["epoch"], "groups": len(batch),
                          "ranked": rec["ranked"], "clip": step.plan.clip,
                          "floor": step.plan.floor, "mean_length": rec["mean_length"],
                          "prefill_s": rec["prefill_s"], "rollout_s": rec["rollout_s"],
                          "engine": rec["engines"][0],
                          "priority": [t["custom_params"][protocol.PRIORITY] for t in tags],
                          "first_token": [first_token(o) for o in outs],
                          "prompt_tokens": [len(ids[i]) for i, _ in sent],
                          "cached_tokens": [o["meta_info"].get("cached_tokens") for o in outs]})
            print(f"step {rollout_id} ({step.plan.step}, epoch {rec['epoch']}): {wall:.1f} s, "
                  f"mean length {rec['mean_length']:.0f}, reservation {step.plan.clip}, "
                  f"floor {step.plan.floor}", flush=True)
            await between_steps(client, url, args.offload)
        before = (await live.statuses([url], get))[0]
        mark = len(read_events(before["events"])) if before["events"] else 0
        outs, wall = await send(client, [(f"{url}/generate", miles_payload(ids[i],
                                                                          args.max_new_tokens))
                                         for i in batches[TAGGED] for _ in range(args.samples)],
                                args.stagger)
        after = (await live.statuses([url], get))[0]
        print(f"baseline step: {wall:.1f} s", flush=True)
    return {"label": args.label, "model": args.model_path, "kv_tokens": live.kv[url],
            "requests": n, "start": start, "steps": steps,
            "baseline": {"before": before, "after": after, "events_from": mark,
                         "lengths": [finished(o)[0] for o in outs]}}


def free_port() -> int:
    with socket.socket() as s:
        s.bind((HOST, 0))
        return s.getsockname()[1]


def wait_ready(proc: subprocess.Popen, url: str, timeout: float, log: Path) -> None:
    """Wait until the engine answers ``/server_info``."""
    import httpx

    deadline = time.monotonic() + timeout
    while proc.poll() is None:
        try:
            if httpx.get(f"{url}/server_info", timeout=10).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        if time.monotonic() > deadline:
            raise TimeoutError(f"the engine is not up after {timeout:.0f} s; see {log}")
        time.sleep(READY_POLL_S)
    raise RuntimeError(f"the engine exited with status {proc.returncode}; see {log}")


def stop(proc: subprocess.Popen) -> None:
    """Stop the engine and every process it started (its own process group)."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=STOP_WAIT_S)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)  # scheduler processes that outlived the server
    except ProcessLookupError:
        pass
    proc.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", required=True, help="where the logs, events and smoke.json go")
    ap.add_argument("--model-path", default=MODEL, help="a small model in a local HF cache")
    ap.add_argument("--label", default=OURS, help="a label live.plan.check_label accepts")
    ap.add_argument("--groups", type=int, default=8,
                    help="prompt groups per step; the dataset has twice as many")
    ap.add_argument("--samples", type=int, default=8, help="samples per prompt, the RL run's 8")
    ap.add_argument("--max-new-tokens", type=int, default=512, help="the response limit")
    ap.add_argument("--kv", type=int, default=6144,
                    help="KV pool (tokens); the default lets an empty engine admit about 11 "
                    "requests of a 64-request step at SGLang's stock reservation (prompts of 54 "
                    "tokens on average, a 512-token limit) and about 30 at a reservation of 150 "
                    "tokens, so every step takes several prefills and, after the first, Design "
                    "3's floor is 3 (at 12,288 tokens steps 1 and 2 fit at once and the gate "
                    "never holds for memory)")
    ap.add_argument("--stagger", type=float, default=0.005,
                    help="seconds between a step's requests (lowest priority first)")
    ap.add_argument("--port", type=int, default=0, help="the engine's port (0: a free one)")
    ap.add_argument("--offload", action="store_true",
                    help="--enable-memory-saver, and release and resume the KV cache and CUDA "
                    "graphs between steps, as Miles' colocated loop does")
    ap.add_argument("--launch-timeout", type=float, default=900.0,
                    help="seconds the engine may take to start (kernels may compile first)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the server command and environment, start nothing")
    args = ap.parse_args()
    c = check_label(args.label)
    if c is None:
        ap.error(f"{args.label} is the Baseline; the smoke test needs our design's label")
    n = args.groups * args.samples
    timeout = float(os.environ.get(protocol.ARRIVAL_TIMEOUT_ENV, protocol.ARRIVAL_TIMEOUT_DEFAULT))
    if not 0 < args.stagger * (n - 1) < timeout:
        ap.error(f"a step's {n} requests must arrive over more than 0 and less than the arrival "
                 f"timeout of {timeout:g} s (--stagger)")
    out = Path(args.out_dir).resolve()
    port = args.port or free_port()
    url = f"http://{HOST}:{port}"
    cmd = server_command(args.model_path, port, c, n, args.kv, args.offload)
    env = server_env(out / "rollout_sched/engines")
    if args.dry_run:
        print(f"# {args.label}: {TAGGED} steps of {n} requests and one Baseline step, "
              f"KV pool {args.kv} tokens")
        print(" ".join(f"{k}={v}" for k, v in env.items()))
        print(" ".join(cmd))
        parsed = vars(sglang_parse(cmd[3:]))
        print("# SGLang reads:", json.dumps({k: parsed[k] for k in (
            "enable_priority_scheduling", "disable_priority_preemption", "max_running_requests",
            "cuda_graph_max_bs_decode", "radix_eviction_policy", "max_total_tokens",
            "enable_metrics", "skip_server_warmup", "cuda_graph_backend_prefill",
            "enable_memory_saver")}))
        return
    out.mkdir(parents=True, exist_ok=True)
    log = out / "server.log"
    with open(log, "w") as f:
        proc = subprocess.Popen(cmd, env=os.environ | env, stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True)
    try:
        wait_ready(proc, url, args.launch_timeout, log)
        report = asyncio.run(play(args, url, out))
    finally:
        stop(proc)
    events = read_events(report["start"]["events"]) if report["start"].get("events") else []
    results = checks(report, events, log.read_text(errors="replace"), c)
    (out / "smoke.json").write_text(json.dumps({"checks": results, "report": report}, indent=1))
    for r in results:
        print(f"{'PASS' if r['ok'] else 'FAIL'}  {r['check']}: {r['detail']}")
    sys.exit(0 if all(r["ok"] for r in results) else 1)


if __name__ == "__main__":
    main()
