"""Step times for the rollout simulator, from a fitted step model.

Decode steps dominate a rollout (one per generated token), so their times are
tabulated once per (batch size B, mean context per request) and interpolated
in the context; a run of decode steps with a fixed batch then costs one
vectorized lookup. The table assumes every request in the batch has the mean
context; ``check_decode`` measures what that costs in accuracy on real batches.
Prefill (extend) steps are rare and use the full step model.

Times include the engine-run calibration multipliers of the exported model. Tables are cached
under data/cache, keyed by the exported model, the architecture and the code that computes them.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from rollout_sched.perf import model_spec
from rollout_sched.perf import step_model as sm
from rollout_sched.perf.model_spec import ModelSpec

ROOT = Path(__file__).resolve().parents[2]
CONTEXT_GRID = np.unique(np.geomspace(1, 32768, 61).round())
# SGLang's overlap scheduler launches a step while the GPU still runs the previous one: the CPU
# launch of a step that follows a decode step starts this long after that step starts on the GPU
# (Moonlight's one-token refills in the H200 replays of Nov 30: 3.2 ms)
LAUNCH_LAG = 3e-3
# the code a decode table depends on: a change to it invalidates cached tables
CODE_VERSION = hashlib.sha1(b"".join(
    Path(f).read_bytes() for f in (sm.__file__, model_spec.__file__, __file__))).hexdigest()[:12]


class StepCost:
    def __init__(self, model_path: str | Path, model_config: str | Path, max_batch: int = 1024,
                 cache_dir: str | Path | None = ROOT / "data/cache"):
        self.model, self.eng, overhead = sm.load(model_path)
        self.spec = ModelSpec.from_hf_config(model_config)
        # KV-cache bytes of one token on one GPU: its tensor-parallel share of the KV heads (MLA:
        # the whole latent, replicated on every rank)
        self.kv_bytes = self.spec.shard(self.eng.tp_size).kv_bytes_per_token
        overhead = overhead or {}
        self.scale_decode = overhead.get("scale_decode", 1.0)
        self.scale_extend = overhead.get("scale_prefill", 1.0)
        self.scale_mixed = overhead.get("scale_mixed", self.scale_extend)
        self.max_batch = max_batch
        self.grid = CONTEXT_GRID
        key = hashlib.sha1(json.dumps([Path(model_path).read_text(), str(self.spec), max_batch,
                                       self.grid.tolist(), CODE_VERSION]).encode()).hexdigest()[:12]
        cache = Path(cache_dir) / f"decode_table_{key}.npy" if cache_dir else None
        if cache and cache.exists():
            self.table = np.load(cache)
        else:
            self.table = self._build()
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_suffix(f".{os.getpid()}.npy")  # parallel workers: replace atomically
                np.save(tmp, self.table)
                os.replace(tmp, cache)

    def _build(self) -> np.ndarray:
        """table[B, j]: decode step time of B requests, each attending to grid[j] tokens."""
        table = np.zeros((self.max_batch + 1, len(self.grid)))
        for b in range(1, self.max_batch + 1):
            work = sm.stack_work([sm.step_work(self.spec, self.eng, sm.Step.decode(np.full(b, k)))
                                  for k in self.grid])
            table[b] = self.model.predict_work(work)
        return table * self.scale_decode

    def decode_step(self, b: int, mean_context) -> np.ndarray:
        return np.interp(mean_context, self.grid, self.table[b])

    def decode_run(self, b: int, context_sum: float, n: int) -> float:
        """Time of n decode steps of the same b requests, whose contexts (tokens
        attended, including the new one) sum to context_sum at the first step."""
        if n <= 0 or b == 0:
            return 0.0
        return float(self.decode_step(b, context_sum / b + np.arange(n)).sum())

    def extend(self, prefix, extend, mixed: bool = False, overlap: float = 0.0) -> float:
        """Prefill step; ``mixed`` when it also carries decode rows (one new token each).
        ``overlap``: GPU time of the decode step it follows, behind which the overlap scheduler
        hides its CPU launch from ``LAUNCH_LAG`` on (matters for eager, launch-bound steps)."""
        step = sm.Step("extend", np.asarray(prefix, float), np.asarray(extend, float))
        parts = self.model.predict_parts(sm.stack_work([sm.step_work(self.spec, self.eng, step)]))
        p = self.model.params
        launch = np.maximum(parts["launch"] - max(overlap - LAUNCH_LAG, 0.0), 0.0)
        t = sm.smax(parts["gpu"], launch, 1.0 + p["p_launch"]) + p["t_step"]
        return float(t[0]) * (self.scale_mixed if mixed else self.scale_extend)

    def check_decode(self, contexts: list[np.ndarray]) -> np.ndarray:
        """Table time / full step-model time for the given decode batches."""
        out = []
        for ctx in contexts:
            full = self.model.predict(self.spec, self.eng, sm.Step.decode(ctx)) * self.scale_decode
            out.append(float(self.decode_step(len(ctx), ctx.mean())) / full)
        return np.array(out)


# SGLang's decode CUDA-graph batch sizes above 256 when --cuda-graph-max-bs-decode is raised
CAPTURE_ABOVE_256 = (*range(272, 513, 16), *range(544, 1025, 32))


def h200_tp2_qwen3_8b(graphs: int = 256, **kw) -> StepCost:
    """The default setup of the studies: Qwen3-8B on H200 with TP 2. ``graphs``: the largest
    CUDA-graph decode batch (SGLang's default 256; the model is fitted up to 1,024)."""
    return qwen3_8b("h200b-tp2", graphs, **kw)


def qwen3_8b(host: str = "h200b-tp2", graphs: int | None = None, **kw) -> StepCost:
    """Qwen3-8B with the step model of ``host`` (a directory of configs/step_model, e.g.
    ``fasrc-h100-tp4``). ``graphs``: the largest CUDA-graph decode batch, if not SGLang's
    default for that setup (256, or 512 with TP 4 on H100). Above the default, the models of
    h200b and h200b-tp2 are fitted on profiles with graphs up to 1,024; others extrapolate."""
    return step_cost(host, "Qwen3-8B", graphs, **kw)


def step_cost(host: str, model: str, graphs: int | None = None, **kw) -> StepCost:
    """``model`` (a name in configs/models) with the step model of ``host``; see ``qwen3_8b``."""
    path = ROOT / f"configs/step_model/{host}/{model}.json"
    d = json.loads(path.read_text())
    default = d["engine"]["decode_capture_bs"]
    if graphs is not None and graphs != max(default):
        caps = [b for b in default if b <= min(graphs, 256)]
        d["engine"]["decode_capture_bs"] = caps + [b for b in CAPTURE_ABOVE_256 if b <= graphs]
        path = ROOT / f"data/cache/{host}_{model}_graphs{graphs}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text() != json.dumps(d):
            tmp = path.with_suffix(f".{os.getpid()}.tmp")  # parallel workers: replace atomically
            tmp.write_text(json.dumps(d))
            os.replace(tmp, path)
    return StepCost(path, ROOT / f"configs/models/{model}", **kw)
