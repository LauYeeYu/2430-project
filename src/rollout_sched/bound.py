"""Lower bound on the makespan of one rollout when every length is known (ILP).

The bound holds for any schedule in the simulator (``sim.Rollout``) in which
requests do not move between replicas. Its ingredients:

1. **A separable under-estimate of the decode step time.** For every batch
   size B and mean context k, ``f(B) + c * B * k <= tau(B, k)``, where f is
   convex and piecewise linear with pieces ``a_j + b_j * B`` (``a_j >= 0``) and
   c >= 0 is a per-token KV cost. Fitted by an LP on the simulator's table.
2. **A per-replica bound.** A replica that runs requests with decode counts
   ``d_i = L_i - 1`` takes at least ``M_r = max_i d_i`` decode steps, which
   carry ``W_r = sum_i d_i`` request-steps in total. By convexity, spreading
   them evenly is the cheapest, so ``sum_t f(B_t) >= max_j (a_j * M_r + b_j * W_r)``.
   The KV term ``c * sum_t sum_i k_i(t)`` does not depend on when a request
   runs: it is ``c * A_r`` with ``A_r = sum_i sum_{s<d_i} (p_i + 1 + s)``.
   Prefill costs at least ``pi`` per new token: the group's prompt once per
   replica (shared prefix), one token per other sample.
3. **A memory floor** (optional, a KV pool of ``pool`` tokens). Every decode
   step must fit in the pool. A request that has generated g tokens holds at
   least g slots during a decode step (SGLang allocates its last token's KV in
   that step; the simulator holds one more), so over its d_i steps it holds
   ``d_i (d_i + 1) / 2`` slot-steps, and its group's prompt (p tokens, stored
   once) stays resident while any of the group's samples decodes, so at least
   as long as the longest one on the replica. With ``K_r`` the sum of both, the
   replica runs ``N_r >= max(M_r, ceil(K_r / pool))`` decode steps, and since
   every ``a_j >= 0``, ``N_r`` takes the place of ``M_r`` in 2. This is proven
   for runs without retraction. A retraction frees the victim's slots until
   its recompute prefill, which also takes the place of a decode step; with
   retractions, as for ``M_r``, and with mixed steps (which the simulator does
   not check against the pool) the bound is only checked empirically.
4. **The ILP** chooses the replica of every request (or every group) to
   minimize the largest per-replica bound. Gurobi is used when available, else
   HiGHS (scipy).
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from rollout_sched.cost import StepCost

B_BREAKS = (1, 2, 4, 8, 16, 32, 64, 128, 192, 256, 257, 320, 384, 512, 768, 1024)


@dataclass(frozen=True)
class Envelope:
    a: np.ndarray  # intercepts of the pieces of f
    b: np.ndarray  # slopes
    c: float  # per KV token per step
    pi: float  # per prefill token

    def f(self, batch) -> np.ndarray:
        batch = np.asarray(batch, dtype=float)
        return np.max(self.a[:, None] + self.b[:, None] * batch[None], axis=0)


def fit_envelope(cost: StepCost, min_context: float = 100.0) -> Envelope:
    """Largest convex-in-B plus linear-in-KV function below the decode table
    (for mean contexts >= min_context), and the cheapest prefill token."""
    max_b = min(cost.max_batch, B_BREAKS[-1])
    breaks = np.array([b for b in B_BREAKS if b <= max_b])
    cols = cost.grid >= min_context
    ks = cost.grid[cols]
    nv = len(breaks) + 1  # f at the breakpoints, then c
    rows, rhs = [], []
    for b in range(1, max_b + 1):  # f(b) + c b k <= tau(b, k)
        j = min(np.searchsorted(breaks, b, side="right") - 1, len(breaks) - 2)
        w = (b - breaks[j]) / (breaks[j + 1] - breaks[j])
        for k, tau in zip(ks, cost.table[b, cols], strict=True):
            row = np.zeros(nv)
            row[j], row[j + 1], row[-1] = 1 - w, w, b * k
            rows.append(row)
            rhs.append(tau)
    slopes = []  # convexity: slope j+1 >= slope j; intercepts >= 0
    for j in range(len(breaks) - 1):
        s = np.zeros(nv)
        s[j], s[j + 1] = -1 / (breaks[j + 1] - breaks[j]), 1 / (breaks[j + 1] - breaks[j])
        slopes.append(s)
    for j in range(len(slopes) - 1):
        rows.append(slopes[j] - slopes[j + 1])
        rhs.append(0.0)
    for j, s in enumerate(slopes):  # a_j = f(B_j) - slope_j B_j >= 0
        rows.append(s * breaks[j] - np.eye(nv)[j])
        rhs.append(0.0)
    # tightest where rollouts run: weight every (B, k) of the table equally
    obj = np.zeros(nv)
    for b in range(1, max_b + 1):
        j = min(np.searchsorted(breaks, b, side="right") - 1, len(breaks) - 2)
        w = (b - breaks[j]) / (breaks[j + 1] - breaks[j])
        obj[j] += 1 - w
        obj[j + 1] += w
        obj[-1] += b * np.mean(ks[ks <= 2000])
    res = linprog(-obj, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=[(0, None)] * nv,
                  method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    fv, c = res.x[:-1], res.x[-1]
    b_ = np.diff(fv) / np.diff(breaks)
    a_ = fv[:-1] - b_ * breaks[:-1]
    s = 1 - 1e-5  # HiGHS's feasibility tolerance can leave the fit ~1e-6 above the table
    env = Envelope(s * np.maximum(a_, 0.0), s * b_, s * float(c), prefill_token_floor(cost))
    _check(cost, env, ks, cols, max_b)
    return env


def _check(cost, env, ks, cols, max_b):
    for b in range(1, max_b + 1):
        under = env.f([b])[0] + env.c * b * ks
        if np.any(under > cost.table[b, cols] * (1 + 1e-9)):
            raise RuntimeError(f"envelope above the step time at B={b}")


def prefill_token_floor(cost: StepCost) -> float:
    """Smallest prefill time per new token over typical steps (lower bound per token)."""
    best = np.inf
    for n in (1, 2, 4, 8, 16, 32, 64, 80):
        for p in (50, 100, 200, 400):
            if n * p <= 8192:
                best = min(best, cost.extend(np.zeros(n), np.full(n, p)) / (n * p))
    for t in (1024, 2048, 4096, 8192):
        best = min(best, cost.extend(np.zeros(1), np.full(1, t)) / t)
    return float(best)


def kv_area(length, group, prompt_len) -> float:
    """``K_r`` of the module doc for requests all on one replica: the KV slot-steps their decode
    steps hold at least (own tokens, and each group's prompt while its longest sample decodes)."""
    d = np.asarray(length, dtype=float) - 1
    p = np.asarray(prompt_len, dtype=float)
    if group is None:
        raise ValueError("the memory floor needs each request's group")
    groups, g = np.unique(group, return_inverse=True)
    resident = np.zeros(len(groups))
    np.maximum.at(resident, g, p * d)
    return float((d * (d + 1) / 2).sum() + resident.sum())


def replica_bound(env: Envelope, length, prompt_len, n_groups_prompt_tokens: float = 0.0,
                  group=None, pool: int | None = None):
    """The per-replica bound for a given set of requests (all on one replica); with a KV
    ``pool`` (tokens), the memory floor too, which needs each request's ``group``."""
    d = np.asarray(length, dtype=float) - 1
    p = np.asarray(prompt_len, dtype=float)
    m, w = d.max(initial=0), d.sum()
    if pool is not None:
        m = max(m, np.ceil(kv_area(length, group, prompt_len) / pool))
    area = (d * (p + 1) + d * (d - 1) / 2).sum()
    return float(np.max(env.a * m + env.b * w) + env.c * area
                 + env.pi * (n_groups_prompt_tokens + len(d)))


def counting_bound(env: Envelope, length, group, prompt_len, n_replicas: int,
                   pool: int | None = None) -> float:
    """A closed-form lower bound for the same problem as ``ilp_bound``.

    For a threshold D, let S be the requests with d_i >= D, held by q replicas
    (1 <= q <= min(|S|, R)). Each of those runs >= D decode steps, so for every
    piece j: q T >= q a_j D + work_j(S), and summing over all replicas,
    R T >= a_j (d_max + (q - 1) D) + work_j(all), where work_j = b_j W + c A +
    pi P. The bound is max over D of min over q of the larger of the two.
    It is weak when few requests are long, strong when many are (where the
    ILP's LP relaxation is weak), so the ILP uses it as a cut. With a KV
    ``pool`` per replica, the replicas that hold a set of requests also run at
    least its ``K`` (``kv_area``, each prompt counted once) / pool decode steps
    in total.
    """
    d = np.asarray(length, dtype=float) - 1
    p = np.asarray(prompt_len, dtype=float)
    order = np.argsort(-d, kind="stable")
    d, p = d[order], p[order]
    area = d * (p + 1) + d * (d - 1) / 2
    pre = env.pi * np.ones_like(d)  # prefill: one token each, plus each prompt once
    first = np.unique(np.asarray(group)[order], return_index=True)[1]
    pre[first] += env.pi * (p[first] - 1)
    kv = d * (d + 1) / 2  # memory: own slot-steps, and each prompt while its longest sample runs
    kv[first] += p[first] * d[first]
    R = n_replicas
    best = 0.0
    for s in np.unique(np.r_[np.arange(1, min(len(d), 4 * R) + 1),
                             np.searchsorted(-d, -np.unique(d), side="right")]):
        if s == 0:
            continue
        D = d[s - 1]
        q = np.arange(1, min(s, R) + 1)
        steps_s = steps_all = d[0] + (q - 1) * D  # the q replicas' maxima: d_max, then >= D
        if pool is not None:
            steps_s = np.maximum(steps_s, np.ceil(kv[:s].sum() / pool))
            steps_all = np.maximum(steps_all, np.ceil(kv.sum() / pool))
        lb_q = np.zeros(len(q))
        for aj, bj in zip(env.a, env.b, strict=True):
            w_s = bj * d[:s].sum() + env.c * area[:s].sum() + pre[:s].sum()
            w_all = bj * d.sum() + env.c * area.sum() + pre.sum()
            lb_q = np.maximum(lb_q, np.maximum((aj * steps_s + w_s) / q,
                                               (aj * steps_all + w_all) / R))
        best = max(best, float(lb_q.min()))
    return best


@dataclass
class BoundResult:
    bound: float  # proven lower bound (solver's best bound)
    objective: float  # bound value of the best assignment found
    assignment: np.ndarray  # replica per request
    seconds: float
    status: str


def ilp_bound(env: Envelope, length, group, prompt_len, n_replicas: int,
              by_group: bool = False, time_limit: float = 60.0, solver: str = "auto",
              threads: int = 0, pool: int | None = None) -> BoundResult:
    """Minimize over assignments the largest per-replica bound (see module doc).
    ``by_group`` keeps the samples of a prompt together; ``pool`` (KV tokens per replica) adds
    the memory floor."""
    length = np.asarray(length, dtype=float)
    d = length - 1
    p = np.asarray(prompt_len, dtype=float)
    groups, gidx = np.unique(group, return_inverse=True)
    n, ng, R = len(d), len(groups), n_replicas
    area = d * (p + 1) + d * (d - 1) / 2
    gprompt = np.zeros(ng)
    gprompt[gidx] = p
    if by_group:  # items are groups
        items = [np.flatnonzero(gidx == g) for g in range(ng)]
    else:
        items = [np.array([i]) for i in range(n)]
    ni = len(items)
    imax = np.array([d[it].max() for it in items])
    iw = np.array([d[it].sum() for it in items])
    ia = np.array([area[it].sum() for it in items])
    icount = np.array([len(it) for it in items], dtype=float)
    igroup = np.array([gidx[it[0]] for it in items])

    # variables: x[i, r] (ni*R), y[g, r] (ng*R, prompt computed on r), M[r] (R), T; with a
    # pool, N[r] (R, decode steps) and z[g, r] (ng*R, decode steps with g's prompt held on r)
    nx, ny = ni * R, ng * R
    ix = lambda i, r: i * R + r
    iy = lambda g, r: nx + g * R + r
    im = lambda r: nx + ny + r
    it_ = nx + ny + R
    i_n = lambda r: it_ + 1 + r
    iz = lambda g, r: it_ + 1 + R + g * R + r
    nv = it_ + 1 + (R + ng * R if pool is not None else 0)
    steps = im if pool is None else i_n
    A, lo, hi = [], [], []

    def row(entries, lb, ub):
        A.append(entries)
        lo.append(lb)
        hi.append(ub)

    for i in range(ni):  # each item on one replica
        row({ix(i, r): 1.0 for r in range(R)}, 1.0, 1.0)
    for i in range(ni):
        for r in range(R):
            row({im(r): 1.0, ix(i, r): -imax[i]}, 0.0, np.inf)  # M_r >= d_i x_ir
            row({iy(igroup[i], r): 1.0, ix(i, r): -1.0}, 0.0, np.inf)  # y_gr >= x_ir
    for r in range(R):
        for aj, bj in zip(env.a, env.b, strict=True):
            e = {it_: 1.0, steps(r): -aj}
            for i in range(ni):
                e[ix(i, r)] = -(bj * iw[i] + env.c * ia[i] + env.pi * icount[i])
            for g in range(ng):
                e[iy(g, r)] = -env.pi * (gprompt[g] - 1)
            row(e, 0.0, np.inf)
    if pool is not None:  # N_r >= M_r and N_r >= K_r / pool (continuous: no ceiling)
        iown = np.array([(d[it] * (d[it] + 1) / 2).sum() for it in items])
        for r in range(R):
            row({i_n(r): 1.0, im(r): -1.0}, 0.0, np.inf)
            e = {i_n(r): 1.0}  # (divided by the pool, which keeps the coefficients' range small)
            for i in range(ni):
                e[ix(i, r)] = -iown[i] / pool
            for g in range(ng):
                e[iz(g, r)] = -gprompt[g] / pool
            row(e, 0.0, np.inf)
        for i in range(ni):
            for r in range(R):
                row({iz(igroup[i], r): 1.0, ix(i, r): -imax[i]}, 0.0, np.inf)  # z_gr >= d_i x_ir
    # symmetry: number replicas by their longest item, so the j-th longest item
    # is on one of replicas 0..j and M_0 >= M_1 >= ...
    for r in range(R - 1):
        row({im(r): 1.0, im(r + 1): -1.0}, 0.0, np.inf)
    cut = counting_bound(env, length, group, prompt_len, R, pool)
    row({it_: 1.0}, cut, np.inf)

    data, ri, ci = [], [], []
    for k, e in enumerate(A):
        for j, v in e.items():
            ri.append(k)
            ci.append(j)
            data.append(v)
    Amat = sparse.csr_matrix((data, (ri, ci)), shape=(len(A), nv))
    lo, hi = np.array(lo), np.array(hi)
    integer = np.zeros(nv)
    integer[:nx] = 1
    ub = np.full(nv, np.inf)
    ub[: nx + ny] = 1
    rank = np.empty(ni, dtype=np.int64)
    rank[np.argsort(-imax, kind="stable")] = np.arange(ni)
    for i in np.flatnonzero(rank < R - 1):
        ub[[ix(i, r) for r in range(rank[i] + 1, R)]] = 0
    obj = np.zeros(nv)
    obj[it_] = 1.0

    if solver in ("auto", "gurobi"):
        try:
            return _solve_gurobi(Amat, lo, hi, integer, ub, obj, time_limit, threads, ni, R,
                                 items, n)
        except ImportError:
            if solver == "gurobi":
                raise
    return _solve_highs(Amat, lo, hi, integer, ub, obj, time_limit, ni, R, items, n)


def _assignment(xv, ni, R, items, n):
    x = np.asarray(xv[: ni * R]).reshape(ni, R)
    out = np.zeros(n, dtype=np.int64)
    for i, it in enumerate(items):
        out[it] = int(np.argmax(x[i]))
    return out


def _solve_highs(Amat, lo, hi, integer, ub, obj, time_limit, ni, R, items, n):
    import time

    from scipy.optimize import Bounds, LinearConstraint, milp

    t = time.time()
    res = milp(obj, constraints=LinearConstraint(Amat, lo, hi), integrality=integer,
               bounds=Bounds(np.zeros(len(obj)), ub), options={"time_limit": time_limit})
    if res.x is None:
        raise RuntimeError(res.message)
    bound = getattr(res, "mip_dual_bound", None)
    return BoundResult(float(bound if bound is not None else res.fun), float(res.fun),
                       _assignment(res.x, ni, R, items, n), time.time() - t, str(res.status))


def _solve_gurobi(Amat, lo, hi, integer, ub, obj, time_limit, threads, ni, R, items, n):
    import gurobipy as gp
    from gurobipy import GRB

    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.TimeLimit = time_limit
    if threads:
        m.Params.Threads = threads
    vtype = np.where(integer > 0, GRB.BINARY, GRB.CONTINUOUS)
    x = m.addMVar(len(obj), lb=0.0, ub=ub, vtype=vtype)
    eq = lo == hi
    if eq.any():
        m.addMConstr(Amat[eq], x, "=", lo[eq])
    ge = ~eq & np.isfinite(lo)
    m.addMConstr(Amat[ge], x, ">", lo[ge])
    m.setObjective(obj @ x, GRB.MINIMIZE)
    m.optimize()
    return BoundResult(float(m.ObjBound), float(m.ObjVal), _assignment(x.X, ni, R, items, n),
                       float(m.Runtime), {2: "optimal", 9: "time_limit"}.get(m.Status,
                                                                             str(m.Status)))
