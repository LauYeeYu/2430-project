"""The SGLang plugin of the live scheduler (``live.engine_patch``) without a GPU: switch and
idempotence, the arrival barrier, reservation and priority, the ``/server_info`` status, the TP-rank
agreement, and plugin discovery through the recipe's dist-info (SGLang 0.5.22's own loader)."""

import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rollout_sched.live import engine_patch, protocol

PLUGIN_DIR = Path(__file__).resolve().parents[1] / "recipes/moonlight_gsm8k/sglang_plugin"
CLIP_ENV = "SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION"
TIMEOUT = 10.0  # seconds, the barrier's timeout in these tests


def request(step=None, n=None, retracted=False, **params):
    """A generate request, which the stub below also queues as SGLang's ``Req``."""
    if step is not None:
        params.update({protocol.STEP: step, protocol.STEP_N: n})
    return SimpleNamespace(is_retracted=retracted, priority=None, sampling_params=SimpleNamespace(
        custom_params=params or None, max_new_tokens=1024))


@pytest.fixture
def sglang(monkeypatch):
    """SGLang 0.5.22's classes, with every attribute the plugin patches restored after the test,
    and the plugin not installed yet."""
    pytest.importorskip("torch")
    pytest.importorskip("sglang")
    from sglang.srt import runtime_context
    from sglang.srt.managers import schedule_policy
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
    from sglang.srt.managers.scheduler import Scheduler

    for obj, name in ((Scheduler, "__init__"), (Scheduler, "get_prefill_adder_class"),
                      (Scheduler, "handle_generate_request"), (Scheduler, "on_idle"),
                      (Scheduler, "get_internal_state"), (ScheduleBatch, "retract_decode"),
                      (PrefillAdder, "add_one_req"), (schedule_policy, "CLIP_MAX_NEW_TOKENS"),
                      (engine_patch, "_state")):
        monkeypatch.setattr(obj, name, getattr(obj, name))  # undone after the test
    monkeypatch.delenv(CLIP_ENV, raising=False)
    monkeypatch.delenv(protocol.EVENTS_DIR_ENV, raising=False)
    return SimpleNamespace(Scheduler=Scheduler, ScheduleBatch=ScheduleBatch, policy=schedule_policy,
                           PrefillAdder=PrefillAdder, AddReqResult=AddReqResult,
                           runtime_context=runtime_context)


@pytest.fixture
def engine(sglang, monkeypatch, tmp_path):
    """The plugin installed into an idle fake engine (TP rank 0, events in ``tmp_path``) whose
    SGLang admits whatever is offered; a fake clock; the TP agreement recorded, one rank."""
    sg = sglang
    queued = []

    def handle(sched, recv_req, **kwargs):  # SGLang queues the request
        queued.append(kwargs)
        sched.waiting_queue.append(recv_req)

    def admit(adder, req, *args):  # SGLang's own admission: everything fits
        adder.can_run_list.append(req)
        return sg.AddReqResult.CONTINUE

    monkeypatch.setattr(sg.Scheduler, "handle_generate_request", handle)
    monkeypatch.setattr(sg.Scheduler, "__init__", lambda sched, *a, **kw: None)
    monkeypatch.setattr(sg.Scheduler, "on_idle", lambda sched: None)
    monkeypatch.setattr(sg.PrefillAdder, "add_one_req", admit)
    monkeypatch.setenv(protocol.PATCH_ENV, "1")
    monkeypatch.setenv(protocol.ARRIVAL_TIMEOUT_ENV, str(TIMEOUT))
    monkeypatch.setenv(protocol.EVENTS_DIR_ENV, str(tmp_path))
    clock = SimpleNamespace(t=100.0)
    monkeypatch.setattr(engine_patch, "monotonic", lambda: clock.t)
    syncs = []
    monkeypatch.setattr(engine_patch, "_any_rank", lambda flag: syncs.append(flag) or flag)
    monkeypatch.setattr(sg.runtime_context, "get_parallel", lambda: SimpleNamespace(
        tp_rank=0, tp_size=1, dp_rank=None, attn_dp_enabled=False))
    engine_patch.install()
    idle = SimpleNamespace(reqs=[], batch_is_full=False, is_empty=lambda: True)
    sched = SimpleNamespace(waiting_queue=[], running_batch=idle,
                            server_args=SimpleNamespace(host="10.0.0.7", port=30000),
                            get_num_allocatable_reqs=lambda n, **kw: 512)
    sg.Scheduler.__init__(sched)  # binds the plugin to this scheduler: rank 0, events file
    gated = sg.Scheduler.get_prefill_adder_class(sched)

    def arrive(*reqs):
        for r in reqs:
            sg.Scheduler.handle_generate_request(sched, r)

    def prefill():
        """One prefill round of the idle engine: the results, and the requests admitted."""
        a = object.__new__(gated)
        a.gate, a.can_run_list, a.running_batch = None, [], idle
        out = []
        for r in list(sched.waiting_queue):
            out.append(a.add_one_req(r, False, None))
            if out[-1] != sg.AddReqResult.CONTINUE:
                break
        sched.waiting_queue = [r for r in sched.waiting_queue if r not in a.can_run_list]
        return out, a.can_run_list

    def events():
        path = tmp_path / "engine_10.0.0.7_30000_dp0_tp0.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    return SimpleNamespace(sched=sched, arrive=arrive, prefill=prefill, events=events,
                           state=engine_patch._state, clock=clock, syncs=syncs, queued=queued,
                           go=sg.AddReqResult.CONTINUE, other=sg.AddReqResult.OTHER, **vars(sg))


def test_install_needs_the_switch_and_patches_once(sglang, monkeypatch):
    names = ("__init__", "get_prefill_adder_class", "handle_generate_request", "on_idle",
             "get_internal_state")
    stock = {n: getattr(sglang.Scheduler, n) for n in names}
    for value in (None, "0", "true"):
        if value is None:
            monkeypatch.delenv(protocol.PATCH_ENV, raising=False)
        else:
            monkeypatch.setenv(protocol.PATCH_ENV, value)
        engine_patch.install()
        assert engine_patch._state is None
        assert {n: getattr(sglang.Scheduler, n) for n in names} == stock
    monkeypatch.setenv(protocol.PATCH_ENV, "1")
    engine_patch.install()
    state = engine_patch._state
    patched = {n: getattr(sglang.Scheduler, n) for n in names}
    assert state is not None and all(patched[n] is not stock[n] for n in names)
    engine_patch.install()  # SGLang may load plugins again: nothing is wrapped twice
    assert engine_patch._state is state
    assert {n: getattr(sglang.Scheduler, n) for n in names} == patched


def test_install_skips_processes_without_a_scheduler_and_imports_little():
    """The HTTP server process loads plugins before it imports SGLang's scheduler: nothing is
    patched or imported there, and the plugin never pulls in the simulator (scipy)."""
    code = ("import sys\n"
            "from rollout_sched.live import engine_patch\n"
            "engine_patch.install()\n"
            "print(engine_patch._state is None, "
            "sorted({m.split('.')[0] for m in sys.modules} & {'sglang', 'scipy'}), "
            "'rollout_sched.sim' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**os.environ, protocol.PATCH_ENV: "1"})
    assert out.stdout.split("\n")[0] == "True [] False"


def test_requests_without_tags_run_as_on_stock_sglang(engine):
    clip = engine.policy.CLIP_MAX_NEW_TOKENS
    plain = [request(), request(floor=4), request()]
    plain[0].sampling_params.custom_params = {}
    engine.arrive(*plain)
    assert all(r.priority is None for r in plain) and engine.queued == [{}] * 3
    assert engine.prefill() == ([engine.go] * 3, plain)  # an idle engine is never held for them
    assert engine.policy.CLIP_MAX_NEW_TOKENS == clip and CLIP_ENV not in os.environ
    assert engine.state["holds"] == 0 and engine.state["arrivals"] == {} and engine.syncs == []
    assert engine.state["tagged"] == 0
    assert [e["event"] for e in engine.events()] == ["install", "start"]


def test_priority_is_copied_and_reserve_sets_the_clip(engine):
    from sglang.srt.environ import envs

    clip = engine.policy.CLIP_MAX_NEW_TOKENS
    a, b, c = request(priority=7, reserve=300), request(priority=6, reserve=300), request(reserve=280)
    engine.arrive(a)
    assert a.priority == 7 and engine.policy.CLIP_MAX_NEW_TOKENS == 300
    assert envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.get() == 300  # sglang-miles re-reads it
    engine.arrive(b, c)
    assert b.priority == 6 and c.priority is None and engine.policy.CLIP_MAX_NEW_TOKENS == 280
    assert engine.state["reserve_changes"] == 2
    reserves = [(e["was"], e["clip"]) for e in engine.events() if e["event"] == "reserve"]
    assert reserves == [(clip, 300), (300, 280)]


def test_arrival_barrier_holds_an_idle_engine_until_its_step_is_in(engine, caplog):
    step = [request("s1", 3, priority=3 - i) for i in range(3)]
    engine.arrive(*step[:2])
    assert engine.prefill() == ([engine.other], [])
    engine.clock.t += TIMEOUT / 2
    assert engine.prefill() == ([engine.other], [])  # still the same run of holds
    assert engine.state["holds"] == 1 and engine.state["runs"] == {"arrival": 1}
    assert engine.syncs == [False, False]  # the ranks agree on the clock whenever it holds
    engine.arrive(step[2])
    assert engine.prefill() == ([engine.go] * 3, step) and engine.syncs == [False, False]
    # a late step: released at the timeout with what arrived, logged; its stragglers run at once
    late = [request("s2", 3) for _ in range(3)]
    engine.arrive(late[0])
    engine.clock.t += TIMEOUT - 0.1
    assert engine.prefill() == ([engine.other], [])
    engine.clock.t += 0.2
    with caplog.at_level("WARNING", logger=engine_patch.__name__):
        assert engine.prefill() == ([engine.go], late[:1])
    assert "arrival timeout; step s2 starts with 1 of its 3 requests" in caplog.text
    engine.arrive(*late[1:])
    assert engine.prefill() == ([engine.go] * 2, late[1:]) and engine.state["arrivals"] == {}
    assert engine.state["holds"] == 2 and engine.state["arrival_timeouts"] == 1
    assert engine.state["tagged"] == 6  # late requests count too
    ev = engine.events()
    assert [(e["step"], e["arrived"], e["n"], e["timeout"]) for e in ev if e["event"] == "arrival"] \
        == [("s1", 3, 3, False), ("s2", 1, 3, True)]
    assert [e["waiting"] for e in ev if e["event"] == "start"] == [3, 1, 2]


def test_server_info_reports_the_patches(engine):
    import msgspec
    from sglang.srt.managers.io_struct import GetInternalStateReq, GetInternalStateReqOutput

    own = {"max_running_requests": 512}
    sched = SimpleNamespace(internal_state=SimpleNamespace(
        get_internal_state=lambda req: GetInternalStateReqOutput(internal_state=dict(own))))
    engine.arrive(request(reserve=333))
    out = engine.Scheduler.get_internal_state(sched, GetInternalStateReq())
    st = out.internal_state.pop(protocol.STATUS_KEY)
    assert out.internal_state == own  # SGLang's own state is kept
    assert st["installed"] is True and st["tp_rank"] == 0 and st["clip"] == 333
    assert st["barrier"] is True and st["arrival_timeout"] == TIMEOUT and st["holds"] == 0
    # SGLang sends it to the HTTP server as msgpack
    assert msgspec.msgpack.decode(msgspec.msgpack.encode(st)) == st


def test_on_idle_logs_the_config_once_and_the_counters_when_empty(engine, monkeypatch):
    sched = engine.sched
    sched.max_total_num_tokens, sched.max_running_requests = 800_000, 512
    sched.chunked_prefill_size, sched.page_size = 8192, 1
    sched.enable_priority_scheduling = sched.enable_priority_preemption = True
    sched.server_args.radix_eviction_policy = "priority"
    sched.new_token_ratio_tracker = SimpleNamespace(init=0.7, min=0.1, decay=0.001)
    sched.tp_worker = SimpleNamespace(model_runner=SimpleNamespace())
    monkeypatch.setattr(engine.runtime_context, "get_schedule", lambda: SimpleNamespace(
        retraction_policy="length", schedule_policy="fcfs"))
    engine.Scheduler.on_idle(sched)
    engine.arrive(request("s1", 1))
    engine.Scheduler.on_idle(sched)  # requests wait: not idle
    engine.prefill()
    engine.Scheduler.on_idle(sched)
    ev = engine.events()
    assert [e["event"] for e in ev] == ["install", "config", "idle", "arrival", "start", "idle"]
    assert ev[1]["max_running_requests"] == 512 and ev[1]["radix_eviction_policy"] == "priority"
    assert ev[-1]["steps"] == 1 and ev[-1]["holds"] == 0


def test_a_failed_event_write_turns_events_off_and_the_engine_runs_on(engine, caplog):
    """Events are a record: an OSError writing them (EDQUOT, ENOSPC, ESTALE) must not reach
    SGLang's scheduler loop, which would kill the engine."""
    class Full:
        def write(self, text):
            raise OSError(122, "Disk quota exceeded")

        def close(self):
            raise OSError(122, "Disk quota exceeded")

    engine.state["file"] = Full()
    step = [request("s1", 2, priority=2 - i, reserve=300) for i in range(2)]
    with caplog.at_level("WARNING", logger=engine_patch.__name__):
        engine.arrive(*step)  # the reserve event fails here
        assert engine.prefill() == ([engine.go] * 2, step)  # arrival and start events: no file
    assert "events off" in caplog.text and caplog.text.count("events off") == 1
    assert engine.state["file"] is None and "Disk quota exceeded" in engine.state["events_error"]
    st = engine_patch.status(engine.state)
    assert st["events_error"] == engine.state["events_error"] and st["steps"] == 1
    assert st["tagged"] == 2 and st["clip"] == 300


def test_sglang_serves_the_plans_priorities_in_admission_order(sglang, monkeypatch):
    """SGLang's own ordering of its waiting queue (``SchedulePolicy.calc_priority``), set up from
    the engine's launch flags as SGLang parses them (the smoke test's command, as Miles launches
    an engine): a step's requests, arriving in any order, are admitted in the plan's order, after
    the prompt prefill and before an untagged request (SGLang's default priority for one)."""
    import random

    from sglang.srt.managers.scheduler import Scheduler

    from rollout_sched.live import smoke
    from rollout_sched.live.history import LiveHistory
    from rollout_sched.live.plan import check_label, plan_step
    from rollout_sched.live.rollout import OURS

    flags = smoke.sglang_parse(smoke.server_command("m", 1, check_label(OURS), 64, 9000, False)[3:])
    # the runtime settings calc_priority reads after sorting (no engine runs here)
    monkeypatch.setattr(sglang.policy, "get_disagg", lambda: SimpleNamespace(
        disaggregation_mode="null"))
    monkeypatch.setattr(sglang.policy, "get_memory", lambda: SimpleNamespace(
        radix_eviction_policy=flags.radix_eviction_policy))
    policy = sglang.policy.SchedulePolicy(
        flags.schedule_policy, SimpleNamespace(disable=False, supports_fast_match_prefix=lambda: False),
        False, flags.enable_priority_scheduling, flags.schedule_low_priority_values_first)

    history = LiveHistory()  # epoch 3 is ranked by epoch 2's lengths: p5 longest
    keys = [f"p{i}" for i in range(6)]
    history.record(keys, [[10, 20]] * 6, 0)
    history.record(keys, [[5 * (i + 1), 1] for i in range(6)], 1)
    plan = plan_step(OURS, history, keys, [2] * 6, 1, [10**6], 1024, [50] * 6, "t")
    assert plan.epoch == 3 and plan.engine == [0] * 6 and plan.submit_order[0] == 5
    want = [(g, k) for g in plan.submit_order for k in range(2)]  # the plan's admission order

    def req(priority, what):
        return SimpleNamespace(priority=priority, what=what, time_stats=SimpleNamespace())

    untagged = req(None, "untagged")
    Scheduler._set_or_validate_priority(SimpleNamespace(  # SGLang's default for no priority
        enable_priority_scheduling=flags.enable_priority_scheduling,
        schedule_low_priority_values_first=flags.schedule_low_priority_values_first), untagged)
    queue = [req(plan.params[g][k][protocol.PRIORITY], (g, k)) for g, k in want]
    queue += [untagged, req(protocol.PROMPT_PRIORITY, "prefill")]
    random.Random(0).shuffle(queue)
    for t, r in enumerate(queue):  # queued in arrival order
        r.time_stats.wait_queue_entry_time = float(t)
    policy.calc_priority(queue)
    assert [r.what for r in queue] == ["prefill", *want, "untagged"]


def test_any_rank_agrees_across_processes(tmp_path):
    """Two processes in one gloo group: a flag set on one rank is seen by both."""
    pytest.importorskip("torch")
    pytest.importorskip("sglang")
    code = (
        "import sys, types, torch.distributed as dist\n"
        "from sglang.srt import runtime_context\n"
        "from rollout_sched.live import engine_patch\n"
        "rank = int(sys.argv[1])\n"
        "dist.init_process_group('gloo', init_method=sys.argv[2], rank=rank, world_size=2)\n"
        "group = types.SimpleNamespace(world_size=2, cpu_group=dist.group.WORLD)\n"
        "runtime_context.get_parallel = lambda: types.SimpleNamespace(tp_group=group)\n"
        "print(engine_patch._any_rank(rank == 1), engine_patch._any_rank(False))\n"
        "dist.destroy_process_group()\n")
    store = f"file://{tmp_path}/store"
    procs = [subprocess.Popen([sys.executable, "-c", code, str(r), store], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True) for r in range(2)]
    outs = [p.communicate(timeout=300)[0].strip().splitlines()[-1] for p in procs]
    assert outs == ["True False", "True False"]


def test_dist_info_registers_the_plugin(monkeypatch):
    monkeypatch.syspath_prepend(str(PLUGIN_DIR))
    (ep,) = importlib.metadata.entry_points(group="sglang.srt.plugins", name=protocol.PLUGIN_NAME)
    assert ep.value == "rollout_sched.live.engine_patch:install"
    assert ep.load() is engine_patch.install and ep.dist.version == "0.0.0"


def test_sglang_load_plugins_runs_install(monkeypatch):
    pytest.importorskip("sglang")
    from sglang.srt import plugins

    monkeypatch.syspath_prepend(str(PLUGIN_DIR))
    calls = []
    monkeypatch.setattr(engine_patch, "install", lambda: calls.append(protocol.PLUGIN_NAME))
    group = plugins.GENERAL_PLUGINS_GROUP
    monkeypatch.delenv("SGLANG_PLUGINS", raising=False)  # unset: every plugin found loads
    assert protocol.PLUGIN_NAME in plugins.load_plugins_by_group(group)
    monkeypatch.setenv("SGLANG_PLUGINS", "smg-servicer")  # set: only those it lists
    assert protocol.PLUGIN_NAME not in plugins.load_plugins_by_group(group)
    monkeypatch.setenv("SGLANG_PLUGINS", protocol.PLUGIN_NAME)
    monkeypatch.setattr(plugins, "_plugins_loaded", False)
    plugins.load_plugins()
    plugins.load_plugins()  # SGLang's own once-per-process guard
    assert calls == [protocol.PLUGIN_NAME]
