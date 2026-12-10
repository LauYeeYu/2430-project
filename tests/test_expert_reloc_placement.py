import numpy as np
import pytest

from expert_reloc.placement import (
    TrafficPool,
    apply_swaps,
    cross_recv,
    gpu_of_experts,
    local_search,
    objective,
    plan,
    slot_moves,
)

E, G = 64, 8
NODE = np.arange(G) // 4


def skewed_counts(rng, calls=12, hot=8):
    """[C, 2, E]: a few hot experts, clustered in the default layout's first slots."""
    base = rng.gamma(2.0, 1.0, size=E)
    base[:hot] *= 6
    return rng.poisson(base[None, None, :] * 50, size=(calls, 2, E)).astype(float)


def test_gpu_of_experts_identity_and_permuted():
    assert (gpu_of_experts(np.arange(E), G) == np.arange(E) // 8).all()
    p2l = np.roll(np.arange(E), 8)  # slot 0..7 hold experts 56..63
    g = gpu_of_experts(p2l, G)
    assert (g[56:] == 0).all() and (g[:8] == 1).all()


def test_cross_recv_two_nodes_is_other_node():
    c = np.random.default_rng(0).integers(0, 9, size=(5, 2, E)).astype(float)
    assert np.array_equal(cross_recv(c), c[:, ::-1, :])


def test_local_search_improves_and_respects_limits():
    rng = np.random.default_rng(1)
    counts = skewed_counts(rng)
    recv, w = cross_recv(counts), np.full(len(counts), 1 / len(counts))
    g0 = gpu_of_experts(np.arange(E), G)
    g1, swaps, start, end = local_search(g0, recv, w, NODE, max_swaps=5, min_gain=0.0)
    assert len(swaps) <= 5 and end < start
    assert abs(objective(g1, recv, w, NODE)[0] - end) < 1e-6
    assert all(np.bincount(g1, minlength=G) == E // G)
    g2, _, _, end2 = local_search(g0, recv, w, NODE, max_swaps=200, min_gain=0.0)
    assert end2 <= end and all(np.bincount(g2, minlength=G) == E // G)
    _, swaps3, s3, e3 = local_search(g2, recv, w, NODE, max_swaps=200, min_gain=0.0)
    assert swaps3 == [] and s3 == e3  # converged: no improving swap left


def test_min_gain_blocks_small_swaps():
    rng = np.random.default_rng(2)
    counts = rng.poisson(100, size=(10, 2, E)).astype(float)  # nearly uniform
    recv, w = cross_recv(counts), np.full(10, 0.1)
    g0 = gpu_of_experts(np.arange(E), G)
    _, swaps, _, _ = local_search(g0, recv, w, NODE, max_swaps=50, min_gain=0.5)
    assert swaps == []


def test_apply_swaps_and_slot_moves_emulate_migration():
    rng = np.random.default_rng(3)
    old = rng.permutation(E)
    new = apply_swaps(old, [(int(old[0]), int(old[40])), (int(old[9]), int(old[63])), (int(old[0]), int(old[17]))])
    moves = slot_moves(old, new)
    slots = old.copy()  # slots hold logical experts, as the GPUs' weights would
    snapshot = slots.copy()
    for src, dst in moves:
        slots[dst] = snapshot[src]
    assert np.array_equal(slots, new)
    assert len(moves) == int((old != new).sum())


def test_pool_weights_decay_and_normalize():
    pool = TrafficPool(decay=0.5, max_steps=3)
    for k in range(4):
        pool.add(np.full((2, 2 + k, 2, E), float(k + 1)))
    counts, w = pool.layer_calls(1)
    assert len(pool) == 3 and counts.shape == (3 + 4 + 5, 2, E)
    assert w.sum() == pytest.approx(1.0)
    step_w = [w[:3].sum(), w[3:7].sum(), w[7:].sum()]  # oldest .. newest kept steps
    assert step_w[2] == pytest.approx(2 * step_w[1]) and step_w[1] == pytest.approx(2 * step_w[0])


def test_plan_reduces_objective_per_layer():
    rng = np.random.default_rng(4)
    pool = TrafficPool(decay=0.7, max_steps=4)
    for _ in range(3):
        pool.add(np.stack([skewed_counts(rng) for _ in range(3)]))  # 3 layers
    p2l = np.stack([np.arange(E)] * 3)
    new, plans = plan(p2l, pool, NODE, max_swaps=8, min_gain=0.001)
    for layer, p in enumerate(plans):
        assert p.objective_after <= p.objective_before
        assert sorted(new[layer]) == list(range(E))
        assert int((new[layer] != p2l[layer]).sum()) <= 2 * len(p.swaps)
