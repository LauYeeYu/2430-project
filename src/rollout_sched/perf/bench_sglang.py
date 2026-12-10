"""Time single forward steps of SGLang's ModelRunner on synthetic batches.

A step is a list of requests, each with a cached prefix length and a number of
new tokens to compute this step (extend length):

- ``extend`` steps run in EXTEND mode. A request with extend length 1 over a
  long prefix is what a decode request looks like inside a MIXED (chunked
  prefill + decode) batch, which runs the same kernels on a single GPU.
- ``decode`` steps run in DECODE mode, through the decode CUDA graph when the
  batch fits, with every request at its given context length.

Cached prefixes are never computed: their KV slots are allocated and left with
whatever the pool holds, which does not change the step time. Requests with the
same ``group`` id can share the first ``shared`` tokens of their prefix (the
same physical KV slots, as the radix cache does for samples of one prompt).
With ``kv_layout="interleaved"`` the unshared part of the prefixes is laid out
the way lockstep decoding leaves it in the engine (token j of every request
next to each other) instead of contiguously per request.

The model is loaded the way ``sglang.benchmark.one_batch`` does, but without
its CUDA-graph override, so capture sizes and backends are the engine defaults.
With ``--tp-size N`` it runs one process per tensor-parallel rank on GPUs
0..N-1, all stepping through the same cases; rank 0 times them and writes.
"""

import argparse
import itertools
import json
import multiprocessing as mp
import os
import platform
import sys
import time
from array import array
from pathlib import Path

import numpy as np
import torch
from sglang.benchmark.one_batch import (
    TreeCacheNamespace,
    _init_process_global_configs,
    load_model,
)
from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_tp_group,
)
from sglang.srt.entrypoints.engine import _set_envs_and_config
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import SpawnRanks, get_schedule, publish, spawn_world_rank
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import configure_logger

from rollout_sched.perf.engine_run import parse_server_arg


class _PrefixTreeCache(TreeCacheNamespace):
    """Dummy tree cache that hands out pre-allocated slots as a cached prefix."""

    def prefix_device_indices(self, req):
        return req._bench_prefix_loc


class StepBench:
    def __init__(self, server_args: ServerArgs, port_args: PortArgs, tp_rank: int = 0,
                 temperature: float = 1.0):
        """Load the model as tensor-parallel rank ``tp_rank`` on GPU ``tp_rank``
        (``server_args`` resolved and ``port_args`` made once, by ``main``)."""
        publish(
            server_args,
            role="scheduler",
            ranks=SpawnRanks(
                world_rank=spawn_world_rank(server_args, tp_rank=tp_rank, pp_rank=0),
                gpu_id=tp_rank,
            ),
        )
        _init_process_global_configs()
        configure_logger(server_args, prefix=f" TP{tp_rank}")
        wrapped, _ = load_model(server_args, port_args, tp_rank, tp_rank)
        self.mr = wrapped.torch_runner
        self.server_args = server_args
        self.tp_size = server_args.tp_size
        self.sampling_params = SamplingParams(temperature=temperature, max_new_tokens=1 << 20)
        self.page_size = get_schedule().page_size
        self.vocab = self.mr.model_config.vocab_size
        self._rid = 0

    # ---- engine facts -------------------------------------------------------

    def info(self) -> dict:
        dec = self.mr.decode_cuda_graph_runner
        pre = self.mr.prefill_cuda_graph_runner
        import sglang

        return {
            "gpu": torch.cuda.get_device_name(),
            "num_sms": torch.cuda.get_device_properties(0).multi_processor_count,
            "host": platform.node(),
            "sglang": sglang.__version__,
            "torch": torch.__version__,
            "model_path": self.server_args.model_path,
            "tp_size": self.tp_size,
            "attention_backend": type(self.mr.attn_backend).__name__,
            "page_size": self.page_size,
            "max_total_num_tokens": int(self.mr.max_total_num_tokens),
            "max_running_requests": int(self.mr.req_to_token_pool.size),
            "context_len": int(self.mr.model_config.context_len),
            "decode_graph": type(dec).__name__ if dec is not None else None,
            "decode_capture_bs": list(getattr(dec, "capture_bs", []) or []),
            "prefill_graph": type(pre).__name__ if pre is not None else None,
            "prefill_capture_num_tokens": list(getattr(pre, "capture_num_tokens", []) or []),
        }

    def same_on_all_ranks(self, x) -> bool:
        if self.tp_size == 1:
            return True
        group = get_tp_group()
        out = [None] * group.world_size
        torch.distributed.all_gather_object(out, x, group=group.cpu_group)
        return all(o == out[0] for o in out)

    # ---- batch construction -------------------------------------------------

    def _reset(self):
        self.mr.req_to_token_pool.clear()
        self.mr.token_to_kv_pool_allocator.clear()

    def _make_reqs(self, prefix_lens, extend_lens, group=None, shared=None,
                   kv_layout="contiguous") -> list[Req]:
        reqs = []
        rng = np.random.default_rng(self._rid)
        alloc = self.mr.token_to_kv_pool_allocator
        group = group if group is not None else [None] * len(prefix_lens)
        shared = shared if shared is not None else [0] * len(prefix_lens)
        shared_loc = {}
        group_len = {}  # each group's shared prefix is allocated once, at its largest extent
        for g, s in zip(group, shared, strict=True):
            if g is not None:
                group_len[g] = max(group_len.get(g, 0), s)
        for c, q, g, s in zip(prefix_lens, extend_lens, group, shared, strict=True):
            ids = rng.integers(0, min(self.vocab, 10000), c + q)
            req = Req(
                rid=str(self._rid),
                origin_input_text="",
                origin_input_ids=array("q", ids.tolist()),
                sampling_params=self.sampling_params,
            )
            self._rid += 1
            req.full_untruncated_fill_ids = req.origin_input_ids
            req.logprob_start_len = -1
            req.prefix_len = c
            req.extend_end = c + q
            if g is not None and s > 0 and g not in shared_loc:
                shared_loc[g] = alloc.alloc(group_len[g])
            s = min(s, c) if g is not None else 0
            if s > 0 and shared_loc[g] is None:
                raise RuntimeError(f"KV pool too small for prefix of {c} tokens")
            req._bench_shared = shared_loc[g][:s] if s > 0 else None
            req._bench_own_len = c - s
            reqs.append(req)
        own_lens = np.array([r._bench_own_len for r in reqs])
        own_locs = self._alloc_own(own_lens, kv_layout)
        for req, own in zip(reqs, own_locs, strict=True):
            parts = [x for x in (req._bench_shared, own) if x is not None]
            req._bench_prefix_loc = torch.cat(parts) if parts else None
        return reqs

    def _alloc_own(self, own_lens: np.ndarray, kv_layout: str) -> list:
        """KV slots for each request's unshared prefix tokens."""
        alloc = self.mr.token_to_kv_pool_allocator
        total = int(own_lens.sum())
        if total == 0:
            return [None] * len(own_lens)
        block = alloc.alloc(total)
        if block is None:
            raise RuntimeError(f"KV pool too small for {total} prefix tokens")
        if kv_layout == "interleaved":  # token j of all requests, then token j + 1, ...
            req_idx = np.repeat(np.arange(len(own_lens)), own_lens)
            tok_idx = np.concatenate([np.arange(n) for n in own_lens])
            pos = np.empty(total, dtype=np.int64)
            pos[np.lexsort((req_idx, tok_idx))] = np.arange(total)
            block = block[torch.from_numpy(pos).to(block.device)]
        starts = np.concatenate([[0], np.cumsum(own_lens)])
        return [block[a:b] if b > a else None for a, b in itertools.pairwise(starts)]

    def _extend_batch(self, prefix_lens, extend_lens, group=None, shared=None,
                      kv_layout="contiguous") -> ScheduleBatch:
        reqs = self._make_reqs(prefix_lens, extend_lens, group, shared, kv_layout)
        tree_cache = _PrefixTreeCache(
            page_size=self.page_size,
            device=self.mr.device,
            token_to_kv_pool_allocator=self.mr.token_to_kv_pool_allocator,
        )
        batch = ScheduleBatch.init_new(
            reqs=reqs,
            req_to_token_pool=self.mr.req_to_token_pool,
            token_to_kv_pool_allocator=self.mr.token_to_kv_pool_allocator,
            tree_cache=tree_cache,
            model_config=self.mr.model_config,
            enable_overlap=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        batch.prepare_for_extend()
        if batch.input_ids is None and batch.prefill_input_ids_cpu is not None:
            batch.input_ids = batch.prefill_input_ids_cpu.to(batch.device, non_blocking=True)
            batch.prefill_input_ids_cpu = None
        return batch

    # ---- timing -------------------------------------------------------------

    def _timed_step(self, batch: ScheduleBatch) -> tuple[dict, torch.Tensor]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fb = ForwardBatch.init_new(batch, self.mr, return_hidden_states_before_norm=False)
        t1 = time.perf_counter()
        e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        e0.record()
        out = self.mr.forward(fb)
        e1.record()
        next_ids = self.mr.sample(out.logits_output, fb)
        e2.record()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        return {
            "init_ms": (t1 - t0) * 1e3,
            "forward_ms": e0.elapsed_time(e1),
            "sample_ms": e1.elapsed_time(e2),
            "wall_ms": (t2 - t1) * 1e3,
            "graph": bool(out.can_run_graph),
        }, next_ids

    @torch.no_grad()
    def time_extend(self, prefix_lens, extend_lens, group=None, shared=None,
                    repeats: int = 3) -> dict:
        """One EXTEND step; the first run is warm-up and is discarded."""
        runs = []
        for _ in range(repeats + 1):
            self._reset()
            batch = self._extend_batch(prefix_lens, extend_lens, group, shared)
            m, _ = self._timed_step(batch)
            runs.append(m)
        return _summarize(runs[1:])

    @torch.no_grad()
    def time_decode(self, context_lens, group=None, shared=None, kv_layout="contiguous",
                    steps: int = 6) -> dict:
        """DECODE steps with request i holding context_lens[i] tokens before the step."""
        self._reset()
        ctx = np.asarray(context_lens)
        # Cheap setup: each request extends 1 token over a prefix of ctx - 2, so the
        # first decode step runs at context ctx (seq_len ctx + 1 after its token).
        batch = self._extend_batch((ctx - 2).tolist(), [1] * len(ctx), group, shared, kv_layout)
        _, next_ids = self._timed_step(batch)
        runs = []
        for _ in range(steps + 1):
            batch.input_ids = next_ids.to(torch.int64)
            batch.prepare_for_decode()
            m, next_ids = self._timed_step(batch)
            runs.append(m)
        # The first decode step is warm-up; contexts then grow by 1 token per step,
        # so timed steps attend to context_lens[i] + 1..steps tokens.
        res = _summarize(runs[1:])
        res["context_offset"] = (steps + 1) / 2
        return res


def _summarize(runs: list[dict]) -> dict:
    out = {k: float(np.median([r[k] for r in runs])) for k in runs[0] if k != "graph"}
    out["forward_ms_min"] = float(min(r["forward_ms"] for r in runs))
    out["graph"] = runs[-1]["graph"]
    out["n"] = len(runs)
    return out


PER_REQUEST = ("prefix", "extend", "group", "shared")


def fit_context(case: dict, context_len: int) -> dict | None:
    """The case without its requests longer than the model's context (``None`` if none is
    left), so that a mixed-length batch still runs on a short-context model; the record lists
    the requests that ran and counts the dropped ones."""
    keep = [i for i, (c, q) in enumerate(zip(case["prefix"], case["extend"], strict=True))
            if c + q + 16 <= context_len]
    if len(keep) == len(case["prefix"]):
        return case
    if not keep:
        return None
    out = {k: [v[i] for i in keep] if k in PER_REQUEST and isinstance(v, list) else v
           for k, v in case.items()}
    out["dropped_long"] = len(case["prefix"]) - len(keep)
    out["tag"] = case["tag"] + "_trim"  # e.g. a straggler probe without its straggler
    return out


def run_cases(bench: StepBench, cases: list[dict], out_path: Path, rank0: bool = True) -> None:
    """Time every case that fits; under TP every rank runs this with the same
    cases (in lockstep, through the collectives) and only rank 0 writes."""
    info = bench.info()
    cap = info["max_total_num_tokens"]
    limits = (cap, info["context_len"], info["max_running_requests"])
    if not bench.same_on_all_ranks(limits):
        raise RuntimeError(f"TP ranks disagree on {limits}; they would run different cases")
    if rank0:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_path = Path(os.devnull)
    with open(out_path, "a") as f:
        f.write(json.dumps({"info": info}) + "\n")
        for i, case in enumerate(cases):
            case = fit_context(case, info["context_len"])
            if case is None:
                continue
            need = sum(case["prefix"]) + sum(case["extend"]) + 16 * len(case["prefix"])
            if need > 0.95 * cap or len(case["prefix"]) > info["max_running_requests"] - 2:
                continue
            if case["mode"] == "decode":
                ctx = [c + q for c, q in zip(case["prefix"], case["extend"])]
                res = bench.time_decode(ctx, case.get("group"), case.get("shared"),
                                        case.get("kv_layout", "contiguous"))
            else:
                res = bench.time_extend(case["prefix"], case["extend"], case.get("group"),
                                        case.get("shared"))
            f.write(json.dumps({**case, **res}) + "\n")
            f.flush()
            if rank0 and i % 20 == 0:
                print(
                    f"[{i}/{len(cases)}] {case['mode']} R={len(case['prefix'])} "
                    f"T={sum(case['extend'])} fwd={res['forward_ms']:.3f}ms",
                    file=sys.stderr,
                    flush=True,
                )


def run_rank(server_args, port_args, tp_rank, temperature, cases, out):
    bench = StepBench(server_args, port_args, tp_rank, temperature)
    if tp_rank == 0:
        print(json.dumps(bench.info()), file=sys.stderr, flush=True)
    run_cases(bench, cases, Path(out), rank0=tp_rank == 0)
    if bench.tp_size > 1:
        destroy_model_parallel()
        destroy_distributed_environment()


def main():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parser.add_argument("--cases", required=True, help="JSONL of cases from perf.cases")
    parser.add_argument("--out", required=True)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--server-arg", action="append", default=[],
                        help="extra ServerArgs as key=value (repeatable), as in perf.engine_run")
    args = parser.parse_args()
    for k, v in map(parse_server_arg, args.server_arg):
        if not hasattr(args, k):
            raise SystemExit(f"unknown server arg {k!r}")
        setattr(args, k, v)
    server_args = ServerArgs.from_cli_args(args)
    server_args.resolve_once()
    _set_envs_and_config(server_args)
    port_args = PortArgs.init_new(server_args)
    with open(args.cases) as f:
        cases = [json.loads(line) for line in f if line.strip()]
    rank_args = [(server_args, port_args, r, args.temperature, cases, args.out)
                 for r in range(server_args.tp_size)]
    if len(rank_args) == 1:
        run_rank(*rank_args[0])
        return
    procs = [mp.Process(target=run_rank, args=a) for a in rank_args]
    for p in procs:
        p.start()
    # A rank that dies leaves the others waiting in a collective forever.
    while any(p.is_alive() for p in procs):
        if any(p.exitcode for p in procs):
            for p in procs:
                p.kill()
        time.sleep(2)
    if any(p.exitcode for p in procs):
        raise SystemExit(f"TP ranks failed, exit codes {[p.exitcode for p in procs]}")


if __name__ == "__main__":
    main()
