"""Choose a schedule for each step by replaying the steps before it.

Once a step's rollout is done, its lengths are known, so the cost model can
replay it under every candidate schedule ("expert"), each using only the
predictions it had at the time. Follow the leader: each step runs the expert
with the smallest total replayed time over the last ``window`` steps. There is
no threshold to derive or tune per setup; when the policy drifts (e.g. after
epoch 1) the choice follows within ``window`` steps.

In the study the experts' times are computed for every step anyway, so the
choice is evaluated from those records (identical to replaying online).
"""

import collections


def follow_the_leader(recs: list[dict], experts: list[str], window: int = 20,
                      name: str = "replay") -> list[dict]:
    """Records of the leader-following policy, one per (step, R)."""
    ms = {(r["R"], r["step"], r["policy"]): r for r in recs}
    out = []
    for R in sorted({r["R"] for r in recs}):
        steps = sorted({r["step"] for r in recs if r["R"] == R})
        total = collections.defaultdict(float)
        past = []
        for s in steps:
            if past:
                pick = min(experts, key=lambda e: (total[e], experts.index(e)))
            else:
                pick = experts[0]
            out.append({**ms[(R, s, pick)], "policy": name, "pick": pick})
            past.append(s)
            for e in experts:
                total[e] += ms[(R, s, e)]["makespan"]
            if len(past) > window:
                old = past.pop(0)
                for e in experts:
                    total[e] -= ms[(R, old, e)]["makespan"]
    return out
