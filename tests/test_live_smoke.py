"""The GPU smoke test of the live scheduler (``live.smoke``) without a GPU: the engine it launches
(command and environment, as SGLang's parser reads them) and its checks on made-up runs."""

import copy

import pytest

from rollout_sched.live import protocol, smoke
from rollout_sched.live.plan import check_label
from rollout_sched.live.rollout import OURS

N = 4  # requests per step in the made-up runs


def test_server_command_and_environment(tmp_path, monkeypatch):
    c = check_label(OURS)
    cmd = smoke.server_command("m", 30000, c, 64, 12288, offload=False)
    assert cmd[1:3] == ["-m", "sglang.launch_server"]
    args = cmd[3:]
    for flag in ("--enable-priority-scheduling", "--disable-priority-preemption",
                 "--skip-server-warmup", "--enable-metrics"):
        assert flag in args
    for flag, value in (("--max-running-requests", "512"), ("--cuda-graph-max-bs-decode", "64"),
                        ("--radix-eviction-policy", "priority"), ("--max-total-tokens", "12288")):
        assert args[args.index(flag) + 1] == value
    keep0 = check_label(OURS.replace("keep=1", "keep=0"))
    assert "--radix-eviction-policy" not in smoke.server_command("m", 1, keep0, 64, 1, False)
    assert "--enable-memory-saver" in smoke.server_command("m", 1, c, 64, 1, offload=True)

    monkeypatch.delenv("SGLANG_PLUGINS", raising=False)
    monkeypatch.setenv(protocol.ARRIVAL_TIMEOUT_ENV, "5")
    monkeypatch.setenv("PYTHONPATH", "/elsewhere")
    env = smoke.server_env(tmp_path)
    assert env[protocol.PATCH_ENV] == "1" and env[protocol.EVENTS_DIR_ENV] == str(tmp_path)
    assert env[protocol.ARRIVAL_TIMEOUT_ENV] == "5" and "SGLANG_PLUGINS" not in env
    assert env["PYTHONPATH"].split(":") == [str(smoke.SRC), str(smoke.PLUGIN_DIR), "/elsewhere"]
    assert (smoke.PLUGIN_DIR / "rollout_sched_plugin-0.0.0.dist-info/entry_points.txt").is_file()
    monkeypatch.setenv("SGLANG_PLUGINS", "smg-servicer")
    assert smoke.server_env(tmp_path)["SGLANG_PLUGINS"] == "smg-servicer,rollout_sched"


def test_sglang_reads_the_command():
    pytest.importorskip("sglang")
    args = smoke.sglang_parse(smoke.server_command("m", 1, check_label(OURS), 64, 9000, True)[3:])
    assert (args.enable_priority_scheduling, args.disable_priority_preemption,
            args.max_running_requests, args.cuda_graph_max_bs_decode, args.radix_eviction_policy,
            args.max_total_tokens, args.enable_metrics, args.enable_memory_saver) == \
        (True, True, 512, 64, "priority", 9000, True, True)


def test_admission_order():
    # two prefills: priorities 4, 3 at t=0, then 2, 1 a forward pass later
    assert smoke.admission_order([4, 3, 2, 1], [0.0, 1e-5, 0.02, 0.02001]) == (0, 2)
    assert smoke.admission_order([1, 2, 3, 4], [0.02, 0.02, 0.0, 0.0]) == (0, 2)  # any send order
    assert smoke.admission_order([4, 3, 2, 1], [0.02, 0.0, 0.0, 0.03]) == (2, 3)


def run() -> tuple[dict, list[dict], str]:
    """A made-up run that passes every check: report, events, server log."""
    events = [{"event": "install"}]
    steps = []
    for i, (epoch, ranked, clip) in enumerate(((1, 0, 4096), (1, 0, 200), (2, 2, 180))):
        tag = f"{i}.ab"
        events += [{"event": "start", "waiting": 2},  # the prompt prefill
                   {"event": "arrival", "step": tag, "arrived": N, "n": N, "waited": 0.1,
                    "timeout": False}, {"event": "start", "waiting": N}]
        steps.append({"tag": tag, "epoch": epoch, "groups": 2, "ranked": ranked, "clip": clip,
                      "floor": [2], "priority": [1, 2, 3, 4], "first_token": [0.05, 0.05, 0, 0],
                      "prompt_tokens": [50] * N, "cached_tokens": [49] * N,
                      "engine": {"clip": clip, "holds": 2 * i + 2,
                                 "runs": {"arrival": i + 1, "memory": i + 1},
                                 "tagged": N * (i + 1), "steps": i + 1, "arrival_timeouts": 0,
                                 "reserve_changes": min(i, 2)}})
    status = steps[-1]["engine"]
    mark = len(events)
    events += [{"event": "start", "waiting": 1}, {"event": "start", "waiting": 3}]
    report = {"requests": N, "steps": steps,
              "start": {"installed": True, "tp_rank": 0, "barrier": True, "events": "e.jsonl"},
              "baseline": {"before": dict(status), "after": dict(status), "events_from": mark}}
    return report, events, f"INFO {smoke.PATCHED} (SGLang 0.5.22, TP rank 0 of 1)\n"


def broken(what: str):
    report, events, log = copy.deepcopy(run())
    steps, b = report["steps"], report["baseline"]
    if what == "plugin installed":
        log = "no plugin\n"
    elif what == "arrival barrier":
        events[2] |= {"arrived": N - 1, "timeout": True}
    elif what == "mean-length reservation":
        steps[1]["engine"]["clip"] = 4096
    elif what == "batched admission":
        steps[-1]["engine"]["runs"] = {"arrival": 3}
    elif what == "admission order":
        steps[0]["first_token"] = [0, 0, 0.05, 0.05]  # the lowest priorities went first
    elif what == "keep prompts":
        steps[2]["cached_tokens"][0] = 0
    elif what == "ranking":
        steps[2]["ranked"] = 0
    elif what == "baseline untouched":
        b["after"] = b["after"] | {"clip": 999, "tagged": b["after"]["tagged"] + 1}
        events.insert(b["events_from"], {"event": "arrival", "step": None})
    return report, events, log


CHECKS = ["plugin installed", "arrival barrier", "mean-length reservation", "batched admission",
          "admission order", "keep prompts", "ranking", "baseline untouched"]


def test_checks_pass_on_a_good_run():
    results = smoke.checks(*run(), check_label(OURS))
    assert [r["check"] for r in results] == CHECKS and all(r["ok"] for r in results), results


@pytest.mark.parametrize("what", CHECKS)
def test_each_check_catches_its_failure(what):
    results = smoke.checks(*broken(what), check_label(OURS))
    assert [r["check"] for r in results if not r["ok"]] == [what]


def test_checks_without_a_design_part():
    """A label without the gate, the reservation or the prompt prefill passes those checks."""
    c = check_label(OURS.replace("gate=shadow", "gate=sglang").replace("clip=emean", "clip=stock")
                    .replace("keep=1", "keep=0"))
    report, events, log = run()
    report["steps"][-1]["engine"]["runs"] = {"arrival": 3}
    report["steps"][1]["engine"]["clip"] = 4096
    report["steps"][0]["cached_tokens"] = [0] * N
    assert all(r["ok"] for r in smoke.checks(report, events, log, c))
