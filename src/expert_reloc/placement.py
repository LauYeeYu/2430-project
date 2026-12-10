"""Online expert placement: an exponentially weighted pool of per-call traffic and a swap local search.

Notation
  E experts per MoE layer, G expert-parallel GPUs (E // G expert slots each), N nodes.
  A placement is a slot -> logical expert map ``p2l`` [E]: physical slot s (GPU s // (E // G)) holds the weights of
  logical expert ``p2l[s]`` (the router's / HF checkpoint's expert id).
  A *call* is one execution of a MoE layer by all EP ranks at once (one micro-batch per data-parallel replica). Its
  traffic is ``counts[c, n, e]``: (token, expert) pairs from node n routed to logical expert e.

Objective (as the offline swap search, place_experts_ls.py): an all-to-all lasts as long as the busiest GPU's
cross-node receive takes, so per call the cost is max over GPUs of the pairs it receives from other nodes, and the
objective is the weighted mean of that over the pool's calls. Each step's calls enter the pool with total weight 1;
older steps decay by ``decay`` per step (an exponentially decreasing average over past steps).

The search starts from the current placement and applies the best swap of two experts between two GPUs while the
objective improves by more than ``min_gain`` (relative), at most ``max_swaps`` per layer per call to ``plan``, so the
placement adapts gradually and moves few experts.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


def gpu_of_experts(p2l: np.ndarray, num_gpus: int) -> np.ndarray:
    """slot -> logical map [E] -> GPU of each logical expert [E]."""
    num_experts = len(p2l)
    gpu = np.empty(num_experts, dtype=np.int64)
    gpu[p2l] = np.arange(num_experts) // (num_experts // num_gpus)
    return gpu


def cross_recv(counts: np.ndarray) -> np.ndarray:
    """counts [C, N, E] pairs per source node -> recv [C, N, E]: pairs that reach an expert on node m from other nodes."""
    return counts.sum(1, keepdims=True) - counts


def objective(gpu_of: np.ndarray, recv: np.ndarray, weights: np.ndarray, node_of_gpu: np.ndarray):
    """Weighted mean over calls of the busiest GPU's cross-node receive; also returns per-call GPU loads [C, G]."""
    num_gpus = len(node_of_gpu)
    loads = np.zeros((recv.shape[0], num_gpus))
    for g in range(num_gpus):
        loads[:, g] = recv[:, node_of_gpu[g], gpu_of == g].sum(1)
    return float(weights @ loads.max(1)), loads


def local_search(gpu_of, recv, weights, node_of_gpu, *, max_swaps: int, min_gain: float):
    """Best-improvement swaps between GPUs. Returns (new gpu_of, swaps [(expert_a, expert_b)], start, end)."""
    gpu_of = gpu_of.copy()
    num_gpus = len(node_of_gpu)
    cur, loads = objective(gpu_of, recv, weights, node_of_gpu)
    start, swaps = cur, []
    while len(swaps) < max_swaps and cur > 0:
        best_val, best = cur * (1.0 - min_gain), None
        members = [np.flatnonzero(gpu_of == g) for g in range(num_gpus)]
        for g1 in range(num_gpus):
            for g2 in range(g1 + 1, num_gpus):
                a_set, b_set = members[g1], members[g2]
                n1, n2 = node_of_gpu[g1], node_of_gpu[g2]
                others = np.delete(loads, [g1, g2], axis=1).max(1) if num_gpus > 2 else np.zeros(len(weights))
                # loads of g1 and g2 after swapping every (a in g1, b in g2): [calls, |A|, |B|]
                l1 = loads[:, g1, None, None] - recv[:, n1, a_set][:, :, None] + recv[:, n1, b_set][:, None, :]
                l2 = loads[:, g2, None, None] - recv[:, n2, b_set][:, None, :] + recv[:, n2, a_set][:, :, None]
                obj = np.tensordot(weights, np.maximum(np.maximum(l1, l2), others[:, None, None]), axes=1)
                i, j = np.unravel_index(obj.argmin(), obj.shape)
                if obj[i, j] < best_val:
                    best_val, best = obj[i, j], (int(a_set[i]), int(b_set[j]), g1, g2)
        if best is None:
            break
        a, b, g1, g2 = best
        gpu_of[a], gpu_of[b] = g2, g1
        swaps.append((a, b))
        cur, loads = objective(gpu_of, recv, weights, node_of_gpu)
    return gpu_of, swaps, start, cur


def apply_swaps(p2l: np.ndarray, swaps) -> np.ndarray:
    """Exchange the slots of each swapped pair of logical experts (moves only those two experts)."""
    p2l = p2l.copy()
    for a, b in swaps:
        sa, sb = int(np.flatnonzero(p2l == a)[0]), int(np.flatnonzero(p2l == b)[0])
        p2l[sa], p2l[sb] = b, a
    return p2l


@dataclass
class LayerPlan:
    swaps: list
    objective_before: float
    objective_after: float


class TrafficPool:
    """Per-layer per-call traffic of the last ``max_steps`` steps, step weights decaying by ``decay`` per step."""

    def __init__(self, decay: float, max_steps: int):
        assert 0.0 <= decay < 1.0 and max_steps >= 1
        self.decay = decay
        self._steps: deque[np.ndarray] = deque(maxlen=max_steps)  # each [L, C, N, E]

    def __len__(self):
        return len(self._steps)

    def add(self, counts: np.ndarray) -> None:
        """counts [L, C, N, E] (layers in a fixed order) of one training step."""
        assert counts.ndim == 4 and counts.shape[1] > 0
        self._steps.append(counts.astype(np.float64))

    def layer_calls(self, layer: int) -> tuple[np.ndarray, np.ndarray]:
        """-> (counts [C_total, N, E], per-call weights [C_total] summing to 1) for one layer."""
        parts, weights = [], []
        newest = len(self._steps) - 1
        for age_from_oldest, step in enumerate(self._steps):
            w = self.decay ** (newest - age_from_oldest)
            calls = step[layer]
            parts.append(calls)
            weights.append(np.full(len(calls), w / len(calls)))
        weights = np.concatenate(weights)
        return np.concatenate(parts), weights / weights.sum()


def plan(p2l: np.ndarray, pool: TrafficPool, node_of_gpu: np.ndarray, *, max_swaps: int, min_gain: float):
    """p2l [L, E] -> (new p2l [L, E], [LayerPlan] per layer)."""
    num_gpus = len(node_of_gpu)
    new = p2l.copy()
    plans = []
    for layer in range(p2l.shape[0]):
        counts, weights = pool.layer_calls(layer)
        recv = cross_recv(counts)
        gpu_of = gpu_of_experts(p2l[layer], num_gpus)
        _, swaps, before, after = local_search(gpu_of, recv, weights, node_of_gpu, max_swaps=max_swaps,
                                               min_gain=min_gain)
        new[layer] = apply_swaps(p2l[layer], swaps)
        plans.append(LayerPlan(swaps, before, after))
    return new, plans


def slot_moves(old: np.ndarray, new: np.ndarray) -> list[tuple[int, int]]:
    """Moves (src_slot, dst_slot) that turn placement ``old`` [E] into ``new``: dst receives what src holds now."""
    pos_old = np.empty_like(old)
    pos_old[old] = np.arange(len(old))
    return [(int(pos_old[new[s]]), s) for s in range(len(new)) if new[s] != old[s]]
