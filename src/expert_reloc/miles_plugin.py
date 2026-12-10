"""Dynamic expert relocation for Miles' Megatron trainer (EP all-to-all MoE), installed through Miles' custom hooks.

Before every actor -> SGLang weight update, the trainer re-places the routed experts of each MoE layer across its
expert-parallel GPUs, from an exponentially weighted average of the cross-node traffic of past training steps
(``placement.py``), and moves the moved experts' bf16 weights, fp32 master weights and Adam moments to their new GPUs.

Physical slot s of a layer holds logical expert ``p2l[s]``. The router keeps working in logical expert ids (its
weights, expert bias and optimizer state never move); its outputs are re-indexed into physical slots before dispatch,
so tokens reach the GPU that now holds their expert. The weight update renames every expert to its logical HF
name, so SGLang always receives (and keeps) the original expert layout.

Enable with the train arguments
  --custom-megatron-init-path expert_reloc.miles_plugin.install
  --custom-megatron-before-train-step-hook-path expert_reloc.miles_plugin.before_train_step
and this package on PYTHONPATH. Environment (read by every trainer process):
  EXPERT_RELOC_MODE        ema (default): online relocation | static: only EXPERT_RELOC_INIT | off: no moves
  EXPERT_RELOC_DECAY       0.7   weight decay per step of the traffic pool (exponentially decreasing average)
  EXPERT_RELOC_POOL_STEPS  8     steps kept in the pool
  EXPERT_RELOC_MAX_SWAPS   8     swaps per layer per relocation (each swap moves two experts)
  EXPERT_RELOC_MIN_GAIN    0.005 relative objective improvement a swap must bring
  EXPERT_RELOC_INTERVAL    1     relocate every N training steps
  EXPERT_RELOC_INIT        placement JSON ({"physical_to_logical_map": [[E] per MoE layer]}) or random:<seed>,
                           applied (with expert moves) before the first weight update or training step
  EXPERT_RELOC_RESUME      placement JSON describing a resumed checkpoint's physical layout (set without moves)
  EXPERT_RELOC_LOG_DIR     rank 0 appends one JSON line per relocation to expert_reloc.jsonl and keeps
                           placement_latest.json there
Requires PP 1, expert-tensor-parallel 1, expert-data-parallel 1 (each expert lives on exactly one GPU), and no
reference / teacher / old-actor model (their weight backups would keep the original layout).
"""
from __future__ import annotations

import json
import logging
import os
import re
import socket
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from expert_reloc.placement import TrafficPool, plan, slot_moves

logger = logging.getLogger("expert_reloc")

_EXPERT_PARAM = re.compile(r"decoder\.layers\.(\d+)\.mlp\.experts\.linear_fc([12])\.weight(\d+)$")
_HF_EXPERT_NAME = re.compile(r"^(model\.layers\.(\d+)\.mlp\.experts\.)(\d+)(\..+)$")


class _Config:
    def __init__(self):
        env = os.environ.get
        self.mode = env("EXPERT_RELOC_MODE", "ema")
        assert self.mode in ("ema", "static", "off"), self.mode
        self.decay = float(env("EXPERT_RELOC_DECAY", "0.7"))
        self.pool_steps = int(env("EXPERT_RELOC_POOL_STEPS", "8"))
        self.max_swaps = int(env("EXPERT_RELOC_MAX_SWAPS", "8"))
        self.min_gain = float(env("EXPERT_RELOC_MIN_GAIN", "0.005"))
        self.interval = int(env("EXPERT_RELOC_INTERVAL", "1"))
        self.init = env("EXPERT_RELOC_INIT", "")
        self.resume = env("EXPERT_RELOC_RESUME", "")
        self.log_dir = env("EXPERT_RELOC_LOG_DIR", "")

    def __repr__(self):
        return repr(vars(self))


class _State:
    def __init__(self):
        self.cfg: _Config | None = None
        self.fn_args = None
        self.p2l: dict[int, np.ndarray] = {}  # MoE layer (0-based, as in parameter names) -> slot -> logical [E]
        self.p2l_dev: dict[int, torch.Tensor] = {}  # only for non-identity layers
        self.records: dict[int, list[torch.Tensor]] = defaultdict(list)
        self.pool: TrafficPool | None = None
        self.init_pending = False
        self.ready = False
        self.steps = 0
        self.last_rollout_id = object()
        self.hook_seen = False
        # discovered on first use
        self.layers: list[int] = []
        self.num_experts = 0
        self.local_experts = 0
        self.ep_rank = 0
        self.ep_global_ranks: list[int] = []
        self.node_of_gpu: np.ndarray | None = None
        self.params: dict[tuple[int, int], list[torch.nn.Parameter]] = {}  # (layer, local idx) -> [fc1, fc2]
        self.opt_of: dict[torch.nn.Parameter, object] = {}
        self.expert_bytes = 0


_S = _State()


# ---------------------------------------------------------------- patches


def _patched_router_forward(orig):
    def forward(self, input, *args, **kwargs):
        probs, routing_map = orig(self, input, *args, **kwargs)
        layer = getattr(self, "layer_number", None)
        if layer is None:
            return probs, routing_map
        layer -= 1
        if _S.cfg.mode == "ema":
            _S.records[layer].append(routing_map.sum(0, dtype=torch.int32))
        perm = _S.p2l_dev.get(layer)
        if perm is not None:
            # physical column s <- logical column p2l[s]
            routing_map = routing_map.index_select(1, perm)
            probs = probs.index_select(1, perm)
        return probs, routing_map

    forward.__expert_reloc__ = True
    return forward


def logical_hf_name(name: str) -> str:
    """HF expert tensor name with a physical slot (model.layers.L.mlp.experts.<slot>.*) -> its logical expert id."""
    m = _HF_EXPERT_NAME.match(name)
    if m is None:
        return name
    p2l = _S.p2l.get(int(m.group(2)))
    if p2l is None:
        return name
    return f"{m.group(1)}{int(p2l[int(m.group(3))])}{m.group(4)}"


def _patched_iter_units(orig):
    # Experts are converted and gathered under their physical slot names (the expert gather caches each rank's
    # output layout by name, so those must stay fixed); only the names leaving the iterator become logical ids.
    def _iter_hf_param_units(self, *args, **kwargs):
        for unit in orig(self, *args, **kwargs):
            yield [(logical_hf_name(name), tensor) for name, tensor in unit]

    _iter_hf_param_units.__expert_reloc__ = True
    return _iter_hf_param_units


def _patched_update_receiver_weights(orig):
    def _update_receiver_weights(self, info, debug_weight_update_id, rollout_id):
        if not _S.hook_seen:
            _S.hook_seen = True
            if _rank() == 0:
                logger.warning("expert_reloc: weight-update hook active")
        if rollout_id != _S.last_rollout_id:
            _S.last_rollout_id = rollout_id
            relocate(self.model, self.optimizer, getattr(self, "weights_backuper", None), rollout_id=rollout_id)
        return orig(self, info, debug_weight_update_id, rollout_id)

    _update_receiver_weights.__expert_reloc__ = True
    return _update_receiver_weights


def install(fn_args) -> None:
    """--custom-megatron-init-path hook: runs in every trainer process during Megatron initialization."""
    if _S.cfg is not None:
        return
    _S.cfg = _Config()
    _S.fn_args = fn_args
    _S.pool = TrafficPool(_S.cfg.decay, _S.cfg.pool_steps)
    _S.init_pending = bool(_S.cfg.init)

    from megatron.core.transformer.moe import router as router_mod

    router_mod.TopKRouter.forward = _patched_router_forward(router_mod.TopKRouter.forward)

    from miles.backends.megatron_utils.update_weight.hf_weight_iterator_direct import (
        HfWeightIteratorDirect,
    )

    if not getattr(HfWeightIteratorDirect._iter_hf_param_units, "__expert_reloc__", False):
        HfWeightIteratorDirect._iter_hf_param_units = _patched_iter_units(HfWeightIteratorDirect._iter_hf_param_units)

    classes = _trainer_actor_classes()
    for cls in classes:
        if not getattr(cls.__dict__["_update_receiver_weights"], "__expert_reloc__", False):
            cls._update_receiver_weights = _patched_update_receiver_weights(cls.__dict__["_update_receiver_weights"])
    if _rank() == 0:
        logger.warning(f"expert_reloc installed: {_S.cfg}; weight-update hook on {[repr(c) for c in classes]}")


def _defining_class(cls, attr):
    return next(k for k in cls.__mro__ if attr in k.__dict__)


def _trainer_actor_classes() -> list[type]:
    """The class objects whose _update_receiver_weights the live trainer actor runs. Ray can ship the actor class
    by value, so the importable miles class is not necessarily the one in use: take the class of the actor object
    on the call stack (this hook runs inside its init), plus the importable one."""
    import inspect

    from miles.backends.megatron_utils import actor as actor_mod

    attr = "_update_receiver_weights"
    found = {_defining_class(actor_mod.MegatronTrainRayActor, attr)}
    live = False
    for frame_info in inspect.stack(0):
        obj = frame_info.frame.f_locals.get("self")
        if obj is not None and hasattr(type(obj), attr) and hasattr(obj, "update_weights"):
            found.add(_defining_class(type(obj), attr))
            live = True
    if not live:
        import gc

        for obj in gc.get_objects():
            cls = type(obj)
            if cls.__name__ == "MegatronTrainRayActor" and hasattr(cls, attr):
                found.add(_defining_class(cls, attr))
                live = True
    if not live and _rank() == 0:
        logger.warning("expert_reloc: trainer actor object not found; relying on the importable class")
    return sorted(found, key=id)


def before_train_step(fn_args, rollout_id, step_id, model, optimizer, opt_param_scheduler) -> None:
    """--custom-megatron-before-train-step-hook-path hook. The end-of-step weight backup follows any move made here."""
    if _S.init_pending:
        relocate(model, optimizer, None, rollout_id=None, only_init=True)
    # Train-only runs (--load-debug-rollout-data) never update weights: relocate before each step instead.
    if getattr(fn_args, "debug_train_only", False) and step_id == 0 and rollout_id != _S.last_rollout_id:
        _S.last_rollout_id = rollout_id
        relocate(model, optimizer, None, rollout_id=rollout_id)


# ---------------------------------------------------------------- relocation


def _rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def _discover(model, optimizer) -> None:
    from megatron.core import parallel_state as mpu

    assert mpu.get_pipeline_model_parallel_world_size() == 1, "expert_reloc supports PP 1 only"
    assert not getattr(_S.fn_args, "offload_train", False),         "expert_reloc needs a resident trainer (--no-offload-train): it moves experts while weights are on the GPU"
    assert mpu.get_expert_tensor_parallel_world_size() == 1, "expert_reloc needs expert-tensor-parallel 1"
    ep_group = mpu.get_expert_model_parallel_group()
    ep_size = mpu.get_expert_model_parallel_world_size()
    assert dist.get_world_size() == ep_size, "expert_reloc needs expert-data-parallel 1 (EP = all trainer GPUs)"
    _S.ep_rank = mpu.get_expert_model_parallel_rank()
    _S.ep_global_ranks = list(dist.get_process_group_ranks(ep_group))

    hosts = [None] * dist.get_world_size()
    dist.all_gather_object(hosts, socket.gethostname())
    node_ids = {h: i for i, h in enumerate(dict.fromkeys(hosts))}
    _S.node_of_gpu = np.array([node_ids[hosts[r]] for r in _S.ep_global_ranks])

    chunks = model if isinstance(model, (list, tuple)) else [model]
    found: dict[tuple[int, int], dict[str, torch.nn.Parameter]] = defaultdict(dict)
    for chunk in chunks:
        for name, p in chunk.named_parameters():
            m = _EXPERT_PARAM.search(name)
            if m:
                found[(int(m.group(1)), int(m.group(3)))][m.group(2)] = p
    assert found, "no routed expert parameters found (expects TE grouped-GEMM experts)"
    _S.params = {k: [v["1"], v["2"]] for k, v in sorted(found.items())}
    _S.layers = sorted({layer for layer, _ in _S.params})
    _S.local_experts = 1 + max(i for _, i in _S.params)
    _S.num_experts = _S.local_experts * ep_size
    assert len(_S.params) == len(_S.layers) * _S.local_experts

    subs = getattr(optimizer, "chained_optimizers", None) or [optimizer]
    for params in _S.params.values():
        for p in params:
            owner = [o for o in subs if p in getattr(o, "model_param_group_index_map", {})]
            assert len(owner) == 1, "expert parameter not owned by exactly one distributed optimizer"
            _S.opt_of[p] = owner[0]

    for layer in _S.layers:
        _S.p2l.setdefault(layer, np.arange(_S.num_experts))
    if _S.cfg.resume:
        _set_placement(_load_placement(_S.cfg.resume))
    _S.ready = True
    if _rank() == 0:
        logger.warning(
            f"expert_reloc: {len(_S.layers)} MoE layers {_S.layers[0]}..{_S.layers[-1]}, {_S.num_experts} experts, "
            f"EP {ep_size} on nodes {_S.node_of_gpu.tolist()}"
        )


def _load_placement(spec: str) -> np.ndarray:
    if spec.startswith("random:"):
        rng = np.random.default_rng(int(spec.split(":", 1)[1]))
        return np.stack([rng.permutation(_S.num_experts) for _ in _S.layers])
    p2l = np.asarray(json.loads(Path(spec).read_text())["physical_to_logical_map"], dtype=np.int64)
    assert p2l.shape == (len(_S.layers), _S.num_experts), f"placement {p2l.shape} does not match the model"
    return p2l


def _set_placement(p2l: np.ndarray) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    for layer, row in zip(_S.layers, p2l, strict=True):
        assert sorted(row.tolist()) == list(range(_S.num_experts)), f"layer {layer}: not a permutation"
        _S.p2l[layer] = row.copy()
        if np.array_equal(row, np.arange(_S.num_experts)):
            _S.p2l_dev.pop(layer, None)
        else:
            _S.p2l_dev[layer] = torch.as_tensor(row, dtype=torch.long, device=device)


def _opt_state(p) -> dict[str, torch.Tensor]:
    """Main param + Adam moments of an expert weight; empty before the first optimizer step, when the
    precision-aware optimizer has not created them yet (they are then built from the bf16 weights we move)."""
    try:
        return _S.opt_of[p]._get_main_param_and_optimizer_states(p)
    except KeyError:
        return {}


def _bundle(layer: int, local: int) -> list[torch.Tensor]:
    """All tensors that make up one expert slot, in a fixed order: per weight, the bf16 param and its optimizer state."""
    out = []
    for p in _S.params[(layer, local)]:
        out.append(p.data)
        state = _opt_state(p)
        out.extend(state[k].contiguous() for k in sorted(state))
    return out


def _write_bundle(layer: int, local: int, tensors: list[torch.Tensor]) -> None:
    it = iter(tensors)
    for p in _S.params[(layer, local)]:
        p.data.copy_(next(it))
        keys = sorted(_opt_state(p))
        if keys:
            _S.opt_of[p]._set_main_param_and_optimizer_states(p, {k: next(it) for k in keys})


def _wire(t: torch.Tensor) -> torch.Tensor:
    """Byte view for P2P: optimizer state can hold dtypes NCCL rejects (e.g. int16 master-weight remainders)."""
    return t.reshape(-1).view(torch.uint8)


@torch.no_grad()
def _migrate_layer(layer: int, moves: list[tuple[int, int]]) -> list[int]:
    """Move expert slots of one layer (src -> dst, a permutation's non-fixed points). Returns local dst slots written."""
    me, per = _S.ep_rank, _S.local_experts
    ops, writes = [], []
    for src, dst in moves:
        rs, ls = divmod(src, per)
        rd, ld = divmod(dst, per)
        if me == rs and me != rd:
            ops += [dist.P2POp(dist.isend, _wire(t), _S.ep_global_ranks[rd]) for t in _bundle(layer, ls)]
        if me == rd:
            if me == rs:
                temps = [t.clone() for t in _bundle(layer, ls)]
            else:
                temps = [torch.empty_like(t) for t in _bundle(layer, ld)]
                ops += [dist.P2POp(dist.irecv, _wire(t), _S.ep_global_ranks[rs]) for t in temps]
            writes.append((ld, temps))
    if ops:
        for req in dist.batch_isend_irecv(ops):
            req.wait()
    for ld, temps in writes:
        _write_bundle(layer, ld, temps)
    torch.cuda.synchronize()
    return [ld for ld, _ in writes]


def _move_to(target: np.ndarray, backuper) -> int:
    """Re-place every MoE layer to ``target`` [L, E], moving experts. Returns the number of slots moved (all ranks)."""
    _S.expert_bytes = sum(t.numel() * t.element_size() for t in _bundle(_S.layers[0], 0))
    moved, written = 0, []
    for layer, new in zip(_S.layers, target, strict=True):
        moves = slot_moves(_S.p2l[layer], new)
        if moves:
            written += [(layer, ld) for ld in _migrate_layer(layer, moves)]
            moved += len(moves)
    dist.barrier()
    _set_placement(target)
    if backuper is not None and written:
        _refresh_backup(backuper, written)
    return moved


def _refresh_backup(backuper, written) -> None:
    """Colocated weight updates read the CPU backup taken after training: refresh the slots this rank rewrote."""
    tags = list(backuper.backup_tags)
    assert set(tags) <= {"actor"}, f"expert_reloc cannot keep backups {tags} consistent (drop ref/teacher/old actor)"
    if "actor" not in tags:
        return
    backup = backuper.get("actor")
    offset = _S.ep_rank * _S.local_experts
    names = [(f"module.module.decoder.layers.{layer}.mlp.experts.{fc}.weight{offset + local}", p)
             for layer, local in written
             for fc, p in zip(("linear_fc1", "linear_fc2"), _S.params[(layer, local)], strict=True)]
    if any(name not in backup for name, _ in names):
        logger.warning("expert_reloc: unexpected backup names; taking a full actor backup instead")
        backuper.backup("actor")
        return
    for name, p in names:
        backup[name].copy_(p.data, non_blocking=True)
    torch.cuda.synchronize()


def _take_counts() -> np.ndarray | None:
    """-> this step's traffic [L, C, N, E] (identical on all ranks), or None when nothing was recorded."""
    stray = set(_S.records) - set(_S.layers)
    assert not stray, f"router layer numbers {sorted(stray)} have no routed-expert parameters (layer numbering?)"
    calls = [len(_S.records.get(layer, ())) for layer in _S.layers]
    shapes = [None] * dist.get_world_size()
    dist.all_gather_object(shapes, calls)
    if any(s != shapes[0] for s in shapes) or len(set(shapes[0])) != 1:
        if _rank() == 0:
            logger.warning(f"expert_reloc: uneven router call counts {shapes}; skipping this step's traffic")
        _S.records.clear()
        return None
    num_calls = shapes[0][0]
    if num_calls == 0:
        return None
    local = torch.stack([torch.stack(_S.records[layer]) for layer in _S.layers])  # [L, C, E]
    _S.records.clear()
    gathered = torch.empty((dist.get_world_size(), *local.shape), dtype=local.dtype, device=local.device)
    dist.all_gather_into_tensor(gathered, local.contiguous())
    gathered = gathered.cpu().numpy()  # [W, L, C, E]
    hosts_node = np.zeros(dist.get_world_size(), dtype=np.int64)
    hosts_node[_S.ep_global_ranks] = _S.node_of_gpu
    num_nodes = int(_S.node_of_gpu.max()) + 1
    counts = np.zeros((len(_S.layers), num_calls, num_nodes, _S.num_experts))
    for r in range(dist.get_world_size()):
        counts[:, :, hosts_node[r], :] += gathered[r]
    return counts


def relocate(model, optimizer, backuper, *, rollout_id, only_init: bool = False) -> None:
    if _S.cfg is None or (_S.cfg.mode == "off" and not _S.init_pending):
        return
    if not _S.ready:
        _discover(model, optimizer)
    t0 = time.perf_counter()
    if _S.init_pending:
        _S.init_pending = False
        target = _load_placement(_S.cfg.init)
        moved = _move_to(target, backuper)
        _log({"event": "init", "spec": _S.cfg.init, "moved_slots": moved,
              "moved_gib": moved * _S.expert_bytes / 2**30, "seconds": time.perf_counter() - t0})
    if only_init or _S.cfg.mode != "ema":
        _S.records.clear()
        return
    counts = _take_counts()
    if counts is None:
        return
    _S.pool.add(counts)
    _S.steps += 1
    if _S.steps % _S.cfg.interval:
        return
    t1 = time.perf_counter()
    current = np.stack([_S.p2l[layer] for layer in _S.layers])
    result = [None]
    if _rank() == 0:
        new, plans = plan(current, _S.pool, _S.node_of_gpu, max_swaps=_S.cfg.max_swaps, min_gain=_S.cfg.min_gain)
        result = [(new, [(len(p.swaps), p.objective_before, p.objective_after) for p in plans])]
    dist.broadcast_object_list(result, src=0)
    new, layer_stats = result[0]
    t2 = time.perf_counter()
    moved = _move_to(new, backuper)
    t3 = time.perf_counter()
    before = sum(s[1] for s in layer_stats)
    after = sum(s[2] for s in layer_stats)
    _log({
        "event": "relocate", "rollout_id": rollout_id, "step": _S.steps, "calls": counts.shape[1],
        "pool_steps": len(_S.pool), "swaps": sum(s[0] for s in layer_stats),
        "layers_changed": sum(1 for s in layer_stats if s[0]), "moved_slots": moved,
        "moved_gib": moved * _S.expert_bytes / 2**30,
        "objective_before": before, "objective_after": after,
        "predicted_gain": 1 - after / before if before else 0.0,
        "solve_s": t2 - t1, "migrate_s": t3 - t2, "total_s": t3 - t0,
    })


def _log(record: dict) -> None:
    if _rank() != 0:
        return
    record = {"time": time.time(), **record}
    logger.warning("expert_reloc " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                 for k, v in record.items()}))
    if _S.cfg.log_dir:
        d = Path(_S.cfg.log_dir)
        d.mkdir(parents=True, exist_ok=True)
        placement = {"physical_to_logical_map": [_S.p2l[layer].tolist() for layer in _S.layers],
                     "layers": _S.layers}
        with (d / "expert_reloc.jsonl").open("a") as f:
            f.write(json.dumps({**record, **placement}) + "\n")
        tmp = d / "placement_latest.json.tmp"
        tmp.write_text(json.dumps(placement))
        tmp.replace(d / "placement_latest.json")
