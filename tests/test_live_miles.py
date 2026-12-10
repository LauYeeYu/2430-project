"""The live scheduler's Miles side (``live.rollout``, ``live.miles_rollout``) without a GPU.

Without Miles: prompt keys as ``miles_lengths`` keys the trace, the engine checks against
``/server_info``, and a step's planning, tagging, prompt prefill, refills, recording and log with
fake samples and a fake HTTP layer.

With Miles importable (skipped otherwise), against real Miles code (public 863ec92c28) with real
``parse_args`` arguments, a fake data source and fake HTTP (``get_worker_urls``, ``get``,
``post`` patched): the generate function's requests (untagged ones exactly single_turn's), and
whole steps through ``LiveRolloutFn``, Miles' ``generate_rollout_async``, ``single_turn`` and
``compute_request_payload``, checked against what reaches each engine, Miles' rollout dumps
(``miles_lengths``), the history and the save/load hooks. Run them with Miles on the path and no
GPU visible, e.g.::

    CUDA_VISIBLE_DEVICES= PYTHONPATH=<Miles checkout>:<Miles' dependencies> \\
        python -m pytest tests/test_live_miles.py
"""

import asyncio
import copy
import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from rollout_sched.live import protocol, smoke
from rollout_sched.live.history import LiveHistory
from rollout_sched.live.plan import check_label
from rollout_sched.live.rollout import (
    HISTORY_FILE,
    OURS,
    STEPS_LOG,
    LiveRollout,
    check_engine,
    decode_graph_limit,
    prefill_request,
    prompt_key,
)
from rollout_sched.study_settings import STOCK_CLIP

ROOT = Path(__file__).resolve().parents[1]
URLS = ["http://10.0.0.2:20000", "http://10.0.0.1:20002"]  # unsorted, as a router may list them
ROUTER = "http://127.0.0.1:30000"
KV = 100_000  # tokens per engine's KV pool
BASELINE = "default/clip=stock/graphs=all/running=512"


def server_info(cap: int = 512, eviction: str = "priority", installed: bool = True,
                timeouts: int = 0, states: int = 1, graphs: int = 512) -> dict:
    """An engine's ``GET /server_info`` as SGLang builds it: server args (resolved, as
    ``resolved_dict`` gives them) and the scheduler's ``max_total_num_tokens`` at the top, one
    internal state per DP rank with the plugin's status (``engine_patch.status``)."""
    status = {"installed": True, "sglang": "0.5.22", "tp_rank": 0, "barrier": True,
              "arrival_timeout": 10.0, "events": None, "events_error": None, "clip": STOCK_CLIP,
              "holds": 0, "runs": {}, "tagged": 0, "steps": 0, "arrival_timeouts": timeouts,
              "reserve_changes": 0}
    state = {"effective_max_running_requests_per_dp": cap,
             **({protocol.STATUS_KEY: status} if installed else {})}
    decode = {"backend": "full", "max_bs": graphs,
              "bs": [b for b in (1, 2, 4, 8) if b < graphs] + [graphs]}
    return {"max_total_num_tokens": KV, "enable_priority_scheduling": True,
            "disable_priority_preemption": True, "schedule_low_priority_values_first": False,
            "max_running_requests": cap, "radix_eviction_policy": eviction,
            "cuda_graph_max_bs_decode": graphs,
            "cuda_graph_config": {"decode": decode, "prefill": {"backend": "disabled"}},
            "internal_states": [state] * states}


def plugin(info: dict) -> dict:
    """The plugin's status in an engine's ``server_info``."""
    return info["internal_states"][0][protocol.STATUS_KEY]


def arrive(info: dict, params: dict) -> None:
    """What the plugin counts when a request with ``custom_params`` ``params`` arrives
    (``engine_patch``'s ``on_request`` and, once its step is whole, the barrier)."""
    st, released = plugin(info), info.setdefault("released", set())
    if params.get(protocol.RESERVE) is not None:
        st["clip"] = params[protocol.RESERVE]
    if params.get(protocol.STEP) is not None:
        st["tagged"] += 1
        released.add(params[protocol.STEP])
        st["steps"] = len(released)


def ran(info: dict, step, engine: int) -> None:
    """The plugin's counters on ``engine`` after it ran its share of ``step`` (a LiveStep)."""
    for g, e in enumerate(step.plan.engine):
        for params in step.plan.params[g] if e == engine else []:
            arrive(info, params)


def sglang_requests(payload: dict) -> list[tuple[list[int], object]]:
    """A ``/generate`` body as SGLang's server takes it: the requests it splits into, each with
    its ``SamplingParams`` built, normalized and verified as the tokenizer manager does."""
    from sglang.srt.managers.io_struct import GenerateReqInput
    from sglang.srt.sampling.sampling_params import SamplingParams

    req = GenerateReqInput(**payload)
    req.normalize_batch_and_arguments()
    out = []
    for r in [req] if req.is_single else [req[i] for i in range(req.batch_size)]:
        sp = SamplingParams(**r.sampling_params)
        sp.normalize(None)
        sp.verify(vocab_size=200_000)
        out.append((r.input_ids, sp))
    return out


def test_prefill_is_an_sglang_request():
    """SGLang (the installed 0.5.22) splits the prefill into one request per prompt, each
    generating nothing at the prompts' priority."""
    pytest.importorskip("torch")
    pytest.importorskip("sglang")
    got = sglang_requests(prefill_request([[1, 2, 3], [4, 5]]))
    assert [ids for ids, _ in got] == [[1, 2, 3], [4, 5]]
    for _, sp in got:
        assert sp.max_new_tokens == 0
        assert sp.custom_params == {protocol.PRIORITY: protocol.PROMPT_PRIORITY}


def test_prompt_key_is_miles_lengths_key(tmp_path):
    """A prompt's key is the prompt id ``miles_lengths`` gives it from a rollout dump."""
    torch = pytest.importorskip("torch")
    from rollout_sched import miles_lengths

    prompts = ["<|im_start|>user\nWhat is 1+1?<|im_end|>\n", "Natalia sold clips ... ünïcode"]
    samples = [{"prompt": p, "index": i, "response_length": 3, "tokens": [1, 2, 3, 4, 5],
                "status": "completed", "reward": 1.0} for i, p in enumerate(prompts)]
    (tmp_path / "dumps").mkdir()
    torch.save({"rollout_id": 0, "metadata": {}, "samples": samples}, tmp_path / "dumps/0.pt")
    miles_lengths.convert(tmp_path / "dumps", tmp_path / "out")
    rows = (tmp_path / "out/lengths.csv").read_text().splitlines()[1:]
    assert [r.split(",")[0] for r in rows] == [prompt_key(p) for p in prompts]
    assert prompt_key(prompts[0]) == hashlib.sha1(prompts[0].encode()).hexdigest()[:12]
    with pytest.raises(TypeError, match="apply-chat-template"):
        prompt_key([{"role": "user", "content": "hi"}])


def test_status_is_the_plugins():
    """The fake status above has the plugin's keys (``engine_patch.status``)."""
    pytest.importorskip("torch")
    pytest.importorskip("sglang")
    from rollout_sched.live import engine_patch

    state = {"sglang": "x", "rank": 0, "barrier": True, "timeout": 10.0, "events": None,
             "events_error": None, "holds": 0, "runs": {}, "tagged": 0, "released": set(),
             "arrival_timeouts": 0, "reserve_changes": 0}
    status = server_info()["internal_states"][0][protocol.STATUS_KEY]
    assert set(engine_patch.status(state)) == set(status)


def test_check_engine():
    c = check_label(OURS)
    assert check_engine("u", server_info(), c) == KV
    keep0 = check_label(OURS.replace("keep=1", "keep=0"))
    assert check_engine("u", server_info(eviction="lru"), keep0) == KV
    for info, match in ((server_info(installed=False), "runs stock SGLang"),
                        (server_info(cap=4096), "max_running_requests"),
                        (server_info(eviction="lru"), "radix_eviction_policy"),
                        (server_info(states=2), "2 scheduler states"),
                        ({**server_info(), "enable_priority_scheduling": False}, "priority"),
                        # SGLang would serve the lowest-ranked prompts first
                        ({**server_info(), "schedule_low_priority_values_first": True},
                         "low_priority_values_first")):
        with pytest.raises(RuntimeError, match=match):
            check_engine("u", info, c)
    off = server_info()
    off["internal_states"] = [{**off["internal_states"][0], protocol.STATUS_KEY: {
        **off["internal_states"][0][protocol.STATUS_KEY], "barrier": False}}]
    with pytest.raises(RuntimeError, match="barrier"):
        check_engine("u", off, c)


def test_decode_graph_limit():
    """The largest decode batch on a CUDA graph, from SGLang's resolved ``cuda_graph_config``
    (its shape in the run's ServerArgs dump: decode backend, max_bs and the captured sizes)."""
    assert decode_graph_limit(server_info(graphs=300)) == 300
    off = server_info()
    off["cuda_graph_config"]["decode"]["backend"] = "disabled"  # e.g. --disable-cuda-graph
    assert decode_graph_limit(off) == 0
    assert decode_graph_limit({}) == 0  # an SGLang that does not report it: no graphs assumed
    only_max = server_info()
    del only_max["cuda_graph_config"]["decode"]["bs"]
    assert decode_graph_limit(only_max) == 512


class FakeHTTP:
    """The engines' HTTP endpoints as the rollout process sees them; records every call."""

    def __init__(self, infos: dict[str, dict] | None = None):
        self.infos = infos or {u: server_info() for u in URLS}
        self.calls: list[tuple[str, dict | None]] = []

    async def get(self, url: str) -> dict:
        self.calls.append((url, None))
        return copy.deepcopy(self.infos[url.removesuffix("/server_info")])  # fresh, as over HTTP

    async def post(self, url: str, payload: dict, **kwargs) -> dict:
        await asyncio.sleep(0)  # a real request yields; the step must still wait for it
        self.calls.append((url, payload))
        return {}


def groups_of(prompts: list[str], n: int, lengths: dict[str, int] | None = None) -> list[list]:
    """Groups of ``n`` samples as Miles' data source makes them (each its own metadata)."""
    return [[SimpleNamespace(prompt=p, metadata={"source": "gsm8k"},
                             response_length=(lengths or {}).get(p, 0), status="completed")
             for _ in range(n)] for p in prompts]


def test_live_rollout_rejects_the_baseline_and_unsupported_labels(tmp_path):
    with pytest.raises(ValueError, match="Baseline"):
        LiveRollout(BASELINE, tmp_path)
    with pytest.raises(ValueError, match="not supported live"):
        LiveRollout(OURS.replace("split=dataset", "split=deal"), tmp_path)


def test_live_rollout_steps(tmp_path, caplog):
    """Two steps (two epochs of a four-prompt dataset): tags, prefill, refills, record, log."""
    prompts = [f"prompt {i}" for i in range(4)]
    ids = [[ord(ch) for ch in p] for p in prompts]
    http, live = FakeHTTP(), LiveRollout(OURS, tmp_path)
    urls = sorted(URLS)
    batch = groups_of(prompts, 2)
    with pytest.raises(ValueError, match="sglang-server-concurrency"):  # 3 x 2 engines < 8
        asyncio.run(live.prepare(0, batch, ids, urls, 16, 3, http.get, http.post, None))
    assert not http.calls and protocol.SAMPLE_TAG not in batch[0][0].metadata

    refills = groups_of(["refill"], 2)
    step = asyncio.run(live.prepare(0, batch, ids, urls, 16, 4, http.get, http.post,
                                    lambda n: refills[:n]))
    plan = step.plan
    assert plan.epoch == 1 and plan.clip == STOCK_CLIP and plan.requests == [4, 4]
    for g, group in enumerate(batch):
        for k, s in enumerate(group):
            tag = s.metadata[protocol.SAMPLE_TAG]
            assert s.metadata["source"] == "gsm8k"
            assert tag == {"url": urls[plan.engine[g]], "engine": plan.engine[g],
                           "custom_params": plan.params[g][k]}
            assert tag["custom_params"][protocol.RESERVE] == STOCK_CLIP
            assert tag["custom_params"][protocol.STEP_N] == 4
    # the engines are checked, then each prefills its own prompts, all before prepare returns
    assert [u for u, _ in http.calls[:2]] == [f"{u}/server_info" for u in urls]
    prefills = {u.removesuffix("/generate"): p for u, p in http.calls[2:]}
    assert len(http.calls) == 4 and set(prefills) == set(urls)
    for e, u in enumerate(urls):
        assert prefills[u] == {"input_ids": [ids[g] for g in plan.prefill[e]], "sampling_params": {
            "max_new_tokens": 0, "custom_params": {protocol.PRIORITY: protocol.PROMPT_PRIORITY}}}
        assert sorted(plan.prefill[e]) == [g for g in range(4) if plan.engine[g] == e]

    with pytest.raises(RuntimeError, match="asked for 3 groups"):
        step.get_samples(3)
    assert step.get_samples(4) == [batch[g] for g in plan.submit_order]
    assert step.get_samples(1) == refills and step.refills == 1

    lengths = {"prompt 0": 30, "prompt 1": 10, "prompt 2": 50, "prompt 3": 20}
    done = groups_of(prompts, 2, lengths)
    done[2][1].status = "truncated"
    for e, u in enumerate(urls):
        ran(http.infos[u], step, e)
    plugin(http.infos[urls[1]])["arrival_timeouts"] = 1
    rec = asyncio.run(live.finish(step, done, 1.5, http.get, dataset_epoch=1))
    assert "arrival timeout" in caplog.text
    assert rec["rollout_id"] == 0 and rec["epoch"] == 1 and rec["refill_groups"] == 1
    assert rec["status"] == {"completed": 7, "truncated": 1} and rec["mean_length"] == 27.5
    assert [e["in_step"] for e in rec["engines"]] == [
        {"planned": 4, "tagged": 4, "steps": 1, "arrival_timeouts": t} for t in (0, 1)]
    assert "errors" not in rec
    assert json.loads((tmp_path / STEPS_LOG).read_text()) == json.loads(json.dumps(rec))
    saved = LiveHistory.load(tmp_path / HISTORY_FILE)
    assert saved.to_json() == live.history.to_json() and saved.n_steps == 1

    # epoch 2: ranked by the longest response of epoch 1, reserving its mean
    batch = groups_of(prompts, 2)
    step = asyncio.run(live.prepare(1, batch, ids, urls, 16, 4, http.get, http.post, None))
    assert step.plan.epoch == 2 and step.plan.clip == 28  # round(27.5)
    tops = [max(step.plan.params[g], key=lambda p: p[protocol.PRIORITY]) for g in range(4)]
    for e in range(2):
        mine = [g for g in range(4) if step.plan.engine[g] == e]
        by_priority = sorted(mine, key=lambda g: -tops[g][protocol.PRIORITY])
        assert by_priority == sorted(mine, key=lambda g: -lengths[prompts[g]])
    assert step.plan.params[0][0][protocol.STEP] != plan.params[0][0][protocol.STEP]

    http.infos[urls[0]] = server_info(installed=False)  # an engine restarted without the plugin
    with pytest.raises(RuntimeError, match="runs stock SGLang"):
        asyncio.run(live.finish(step, done, 1.0, http.get))


def test_finish_checks_that_the_tags_reached_the_engines(tmp_path, caplog):
    """After a step, each engine's plugin counters must show its tagged requests at the planned
    reservation; otherwise they ran as SGLang's default there, and the run stops (after the step
    is logged). Lost or repeated requests are only warned about."""
    prompts = [f"prompt {i}" for i in range(4)]
    ids = [[ord(ch) for ch in p] for p in prompts]
    http, live = FakeHTTP(), LiveRollout(OURS, tmp_path)
    urls = sorted(URLS)

    def step_with(arrived: list[int], clip=None):
        """A step whose engine e saw its first ``arrived[e]`` tagged requests (reserving
        ``clip`` instead of the plan's, if given); its log record, or the error raised."""
        step = asyncio.run(live.prepare(live.history.n_steps, groups_of(prompts, 2), ids, urls,
                                        16, 4, http.get, http.post, None))
        for e, u in enumerate(urls):
            mine = [p for g, ps in enumerate(step.plan.params) if step.plan.engine[g] == e
                    for p in ps]
            for params in (mine + mine)[:arrived[e]]:
                arrive(http.infos[u], params)
            if clip is not None:
                plugin(http.infos[u])["clip"] = clip
        try:
            return asyncio.run(live.finish(step, groups_of(prompts, 2, dict.fromkeys(prompts, 9)),
                                           1.0, http.get))
        except RuntimeError as e:
            return e

    with caplog.at_level("WARNING"):
        rec = step_with([4, 5])  # a retried request arrives twice
    assert rec["engines"][1]["in_step"]["tagged"] == 5 and "errors" not in rec
    assert "saw 5 tagged requests of the 4 planned" in caplog.text

    err = step_with([4, 0])  # custom_params dropped on the way to the second engine
    assert isinstance(err, RuntimeError) and "saw none of its 4 tagged requests" in str(err)
    assert urls[1] in str(err) and urls[0] not in str(err)
    logged = json.loads((tmp_path / STEPS_LOG).read_text().splitlines()[-1])
    assert len(logged["errors"]) == 1 and logged["engines"][1]["in_step"]["tagged"] == 0

    err = step_with([4, 4], clip=STOCK_CLIP)  # the reservation did not follow the plan
    assert isinstance(err, RuntimeError) and "reserves 4096 tokens per new request" in str(err)


def test_prepare_checks_decode_graphs(tmp_path):
    """Design 5: decode CUDA graphs for every batch an engine runs in the step, up to the cap."""
    prompts = [f"prompt {i}" for i in range(4)]
    ids = [[ord(ch) for ch in p] for p in prompts]
    urls = sorted(URLS)
    http = FakeHTTP({urls[0]: server_info(), urls[1]: server_info(graphs=3)})
    with pytest.raises(RuntimeError, match="decode CUDA graphs up to 3 requests"):
        asyncio.run(LiveRollout(OURS, tmp_path).prepare(0, groups_of(prompts, 2), ids, urls, 16,
                                                        4, http.get, http.post, None))
    http.infos[urls[1]] = server_info(graphs=4)  # 4 requests per engine: enough
    asyncio.run(LiveRollout(OURS, tmp_path).prepare(0, groups_of(prompts, 2), ids, urls, 16, 4,
                                                    http.get, http.post, None))


# ----------------------------------------------------------------------------------------------
# Against Miles' own code


@pytest.fixture(scope="module")
def miles():
    """Miles' modules (skip without Miles), and ours that need them."""
    if importlib.util.find_spec("miles") is None:
        pytest.skip("Miles is not importable")
    try:
        from miles.ray.rollout import debug_data
        from miles.rollout import base_types
        from miles.rollout.generate_hub import single_turn
        from miles.rollout.inference_rollout import (
            compatibility,
            inference_rollout_common,
            inference_rollout_train,
        )
        from miles.utils import arguments, function_registry, types
        from miles.utils.args.component_rollout import InferenceRuntimeMutState
        from miles.utils.http_utils import init_http_client
    except Exception as e:  # noqa: BLE001 (a missing dependency of Miles, not of ours)
        pytest.skip(f"Miles does not import here: {e!r}")
    from miles.ray.rollout.rollout_executor import _compute_rollout_function_config

    from rollout_sched.live import miles_rollout

    return SimpleNamespace(
        debug_data=debug_data, base_types=base_types, single_turn=single_turn,
        compatibility=compatibility, common=inference_rollout_common,
        train=inference_rollout_train, arguments=arguments,
        registry=function_registry.function_registry, Sample=types.Sample,
        RuntimeState=InferenceRuntimeMutState, init_http_client=init_http_client,
        fn_config=_compute_rollout_function_config, ours=miles_rollout)


class Tokenizer:
    """One token per character; stands in for the model's tokenizer."""

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [ord(ch) for ch in text]

    def decode(self, ids, **kwargs) -> str:
        return "".join(map(chr, ids))


MAX_RESPONSE = 16  # --rollout-max-response-len
PROMPTS = [f"What is 1+{i}?" for i in range(8)]
LENGTHS = {p: 2 + 3 * i for i, p in enumerate(PROMPTS)}  # PROMPTS[5:] are cut at MAX_RESPONSE


class Source:
    """Miles' data source for a dataset of PROMPTS in order: groups of ``n`` samples numbered as
    ``RolloutDataSource`` numbers them; a new epoch when the dataset runs out."""

    def __init__(self, miles, n: int):
        self.miles, self.n = miles, n
        self.epoch_id = self.offset = self.index = self.group = 0

    def get_samples(self, k: int) -> list[list]:
        out = []
        for _ in range(k):
            if self.offset == len(PROMPTS):
                self.epoch_id, self.offset = self.epoch_id + 1, 0
            p = PROMPTS[self.offset]
            self.offset += 1
            out.append([self.miles.Sample(group_index=self.group, index=self.index + i, prompt=p,
                                          label="0", metadata={"source": "toy"})
                        for i in range(self.n)])
            self.index += self.n
            self.group += 1
        return out

    def add_samples(self, groups):
        raise AssertionError("no partial rollouts")


class Engines:
    """Fake HTTP for Miles: the router's worker list, the engines' ``/server_info`` (the plugin's
    counters follow the requests) and ``/generate`` (a response of LENGTHS[prompt] tokens, cut at
    max_new_tokens), and aborts; every POST in arrival order."""

    def __init__(self):
        self.infos = {u: server_info() for u in URLS}
        self.posts: list[tuple[str, dict]] = []

    async def worker_urls(self, args):
        return list(URLS)

    async def get(self, url: str) -> dict:
        return copy.deepcopy(self.infos[url.removesuffix("/server_info")])  # fresh, as over HTTP

    async def post(self, url: str, payload: dict, max_retries: int = 60, headers=None, **kw):
        self.posts.append((url, payload))
        if url.endswith("/abort_request") or payload["sampling_params"]["max_new_tokens"] == 0:
            return {}
        if (engine := url.removesuffix("/generate")) in self.infos:
            arrive(self.infos[engine], payload["sampling_params"].get("custom_params") or {})
        cap = payload["sampling_params"]["max_new_tokens"]
        n = min(LENGTHS[Tokenizer().decode(payload["input_ids"])], cap)
        return {"text": "x" * n, "meta_info": {
            "finish_reason": {"type": "length" if n == cap else "stop"},
            "prompt_tokens": len(payload["input_ids"]), "cached_tokens": 0,
            "completion_tokens": n, "output_token_logprobs": [[-0.5, ord("x")]] * n}}

    def generates(self) -> list[tuple[str, dict]]:
        return [(u, p) for u, p in self.posts
                if u.endswith("/generate") and p["sampling_params"]["max_new_tokens"] > 0]


@pytest.fixture
def run(miles, tmp_path, monkeypatch):
    """Miles' arguments (``parse_args``) for 4 prompts x 2 samples per step on the two URLS, the
    fake HTTP patched in, and our settings in the environment."""
    engines = Engines()
    data = tmp_path / "data.jsonl"
    data.write_text("".join(json.dumps({"input": p, "label": "0"}) + "\n" for p in PROMPTS))
    for mod in (miles.ours, miles.train):
        monkeypatch.setattr(mod, "get_worker_urls", engines.worker_urls)
    monkeypatch.setattr(miles.ours, "get", engines.get)
    for mod in (miles.ours, miles.train, miles.single_turn):
        monkeypatch.setattr(mod, "post", engines.post)
    monkeypatch.setattr(miles.common, "load_tokenizer", lambda *a, **k: Tokenizer())
    monkeypatch.setattr(miles.common, "load_processor", lambda *a, **k: None)
    monkeypatch.setenv("ROLLOUT_SCHED_LOG_DIR", str(tmp_path / "log"))
    monkeypatch.delenv("ROLLOUT_SCHED_LABEL", raising=False)
    monkeypatch.delenv(miles.ours.GENERATE_ENV, raising=False)
    miles.ours._inner.cache_clear()

    def args(*extra: str, generate: bool = True):
        argv = ["pytest", "--train-backend", "fsdp", "--ci-test",
                "--no-enable-sample-ownership-checker", "--rollout-batch-size", "4",
                "--n-samples-per-prompt", "2", "--num-rollout", "4", "--rollout-num-gpus", "2",
                "--rollout-num-gpus-per-engine", "1",
                "--hf-checkpoint", str(ROOT / "configs/models/Qwen3-8B"),  # its config.json only
                "--prompt-data", str(data), "--input-key", "input", "--label-key", "label",
                "--rm-type", "math", "--sglang-router-ip", "127.0.0.1",
                "--sglang-router-port", "30000", "--rollout-max-response-len", str(MAX_RESPONSE),
                "--rollout-function-path", "rollout_sched.live.miles_rollout.LiveRolloutFn",
                "--save-debug-rollout-data", str(tmp_path / "dumps/{rollout_id}.pt"),
                *(["--custom-generate-function-path", miles.ours.GENERATE_PATH]
                  if generate else []), *extra]
        with patch("sys.argv", argv):
            a = miles.arguments.parse_args()
        a.inference_runtime_mut_state.set_(miles.RuntimeState(engine_count=2, gpu_count=2))
        miles.init_http_client(a)
        return a

    def build(a, source=None, **override):
        """The rollout function as Miles builds it; ``override``: fields of the arguments it
        sees that Miles' own checks would not let these arguments set."""
        path = a.rollout_function_path
        view = miles.fn_config(a, path)
        view = type(view).model_validate({**dict(view), **override}) if override else view
        return miles.compatibility.load_rollout_function(
            miles.base_types.RolloutFnConstructorInput(args=view,
                                                       data_source=source or Source(miles, 2)),
            path)

    def step(fn, rollout_id: int):
        return miles.compatibility.call_rollout_function(
            fn, miles.base_types.RolloutFnTrainInput(rollout_id=rollout_id))

    return SimpleNamespace(engines=engines, args=args, build=build, step=step, log=tmp_path / "log")


def test_generate_untagged_is_single_turn_and_tagged_adds_custom_params(miles, run):
    fn = run.build(run.args())

    def fresh():  # the same sample each time (generate fills it in)
        return Source(miles, 1).get_samples(1)[0][0]

    def call(gen, s):
        inp = miles.base_types.GenerateFnInput(state=fn.state, sample=s, evaluation=False,
                                               sampling_params=dict(fn.state.sampling_params))
        asyncio.run(gen(inp))
        return run.engines.posts.pop()

    url, stock = call(miles.single_turn.generate, fresh())
    assert url == f"{ROUTER}/generate"
    assert smoke.miles_payload(stock["input_ids"], MAX_RESPONSE) == stock  # the GPU smoke test's
    assert call(miles.ours.generate, fresh()) == (url, stock)  # byte for byte
    params = {protocol.PRIORITY: 3, protocol.STEP: "0.ab", protocol.STEP_N: 8}
    sample = fresh()
    sample.metadata[protocol.SAMPLE_TAG] = {"url": URLS[0], "engine": 1, "custom_params": params}
    url, payload = call(miles.ours.generate, sample)
    assert url == f"{URLS[0]}/generate"
    assert payload == {**stock, "sampling_params": {**stock["sampling_params"],
                                                    "custom_params": params}}

    seen = []  # another generate function (the recipe's record_routing) is chained

    async def inner(input, url=None):
        seen.append((url, input.sampling_params.get("custom_params")))
        return miles.base_types.GenerateFnOutput(samples=input.sample)

    with (miles.registry.temporary("fake.generate", inner),
          patch.dict("os.environ", {miles.ours.GENERATE_ENV: "fake.generate"})):
        miles.ours._inner.cache_clear()
        asyncio.run(miles.ours.generate(miles.base_types.GenerateFnInput(
            state=fn.state, sample=sample, evaluation=False, sampling_params={})))
    miles.ours._inner.cache_clear()
    assert seen == [(f"{URLS[0]}/generate", params)]


def test_construction_checks(miles, run, monkeypatch):
    with pytest.raises(ValueError, match="custom-generate-function-path"):
        run.build(run.args(generate=False))
    with pytest.raises(ValueError, match="partial-rollout"):
        run.build(run.args("--partial-rollout"))
    with pytest.raises(ValueError, match="submission-granularity"):  # a second batch mid-step
        run.build(run.args("--rollout-submission-granularity", "sample"))
    run.build(run.args("--rollout-submission-granularity", "group"))
    # Miles refuses rollout fault tolerance under --colocate, but not in every run
    with pytest.raises(ValueError, match="fault-tolerance"):
        run.build(run.args(), use_fault_tolerance=True)
    with pytest.raises(ValueError, match="namespaced-radix-cache"):
        run.build(run.args("--namespaced-radix-cache"))

    async def legacy(args, sample, sampling_params):  # Miles' old generate signature
        raise AssertionError

    # a stale or wrong generate function stops the launch instead of failing every request
    with miles.registry.temporary("fake.legacy", legacy):
        for bad in ("no_such_module.generate", "fake.legacy", "miles.rollout.base_types.nothing"):
            monkeypatch.setenv(miles.ours.GENERATE_ENV, bad)
            with pytest.raises(ValueError, match=miles.ours.GENERATE_ENV):
                run.build(run.args())
    monkeypatch.setenv(miles.ours.GENERATE_ENV, "")  # the recipe's value without --record-routing
    monkeypatch.setenv("ROLLOUT_SCHED_LABEL", OURS.replace("keep=1", "keep=0"))
    run.build(run.args("--namespaced-radix-cache"))  # keep=0 prefills no prompts
    monkeypatch.setenv("ROLLOUT_SCHED_LABEL", BASELINE)
    with pytest.raises(ValueError, match="Baseline"):
        run.build(run.args())
    monkeypatch.delenv("ROLLOUT_SCHED_LOG_DIR")
    with pytest.raises(ValueError, match="ROLLOUT_SCHED_LOG_DIR"):
        run.build(run.args())


def test_steps_through_miles(miles, run, tmp_path):
    """Three steps of Ours (epoch 1 of PROMPTS in two steps, then the first half of epoch 2)
    through Miles' own rollout: requests per engine, their order and tags, the training batch, the
    history against Miles' rollout dumps, and the checkpoint hooks."""
    from rollout_sched import miles_lengths

    a = run.args()
    fn = run.build(a)
    assert isinstance(fn, miles.ours.LiveRolloutFn) and fn.live.label == OURS
    urls = sorted(URLS)
    for rollout_id in range(3):
        run.engines.posts.clear()
        out = run.step(fn, rollout_id)
        rec = json.loads((run.log / STEPS_LOG).read_text().splitlines()[-1])
        assert rec["rollout_id"] == rollout_id and rec["refill_groups"] == 0
        assert rec["epoch"] == rec["dataset_epoch"] == 1 + rollout_id // 2
        # the training batch is Miles' batch order, whatever order the requests ran in
        flat = [s for g in out.samples for s in g]
        assert [s.index for s in flat] == sorted(s.index for s in flat)
        miles.debug_data.save_debug_rollout_data(a, flat, rollout_id=rollout_id, evaluation=False)
        # prompts first (one prefill per engine), then every sample at its engine in plan order
        prefills = run.engines.posts[:2]
        assert [u for u, _ in prefills] == [f"{u}/generate" for u in urls]
        assert all(p["sampling_params"]["max_new_tokens"] == 0 for _, p in prefills)
        gens = run.engines.generates()
        assert len(gens) == 8 and not any(u.startswith(ROUTER) for u, _ in gens)
        for e, u in enumerate(urls):
            mine = [p for v, p in gens if v == f"{u}/generate"]
            cps = [p["sampling_params"]["custom_params"] for p in mine]
            assert [c[protocol.PRIORITY] for c in cps] == list(range(len(mine), 0, -1))
            assert {c[protocol.STEP_N] for c in cps} == {len(mine)} == {rec["requests"][e]}
            assert {c[protocol.RESERVE] for c in cps} == {rec["clip"]}
            assert {c[protocol.FLOOR] for c in cps} == {rec["floor"][e]}
            prompt_ids = {tuple(p["input_ids"]) for p in mine}
            assert {tuple(x) for x in prefills[e][1]["input_ids"]} == prompt_ids
            # the rest of each request is Miles' own: same sampling params as stock
            base = {k: v for k, v in mine[0]["sampling_params"].items() if k != "custom_params"}
            assert base == {**fn.state.sampling_params, "max_new_tokens": MAX_RESPONSE}
            # and SGLang takes each as one request that carries its custom_params
            assert [sp.custom_params for p in mine for _, sp in sglang_requests(p)] == cps
            # admission order: blocks of the batch; in epoch 2, longest (in epoch 1) first
            order = list(dict.fromkeys(Tokenizer().decode(p["input_ids"]) for p in mine))
            first = PROMPTS[4 * (rollout_id % 2) + 2 * e:][:2]
            assert order == (first if rollout_id < 2 else sorted(first, key=LENGTHS.get)[::-1])
        # reservation: epoch 1, the mean of the finished steps; epoch 2, epoch 1's mean
        done = PROMPTS[:4 * rollout_id] if rollout_id < 2 else PROMPTS
        assert rec["clip"] == (round(sum(min(LENGTHS[p], MAX_RESPONSE) for p in done) / len(done))
                               if done else STOCK_CLIP)
    # the history is what miles_lengths reads from Miles' dumps of the same steps
    miles_lengths.convert(tmp_path / "dumps", tmp_path / "trace")
    rows = [r.split(",") for r in (tmp_path / "trace/lengths.csv").read_text().splitlines()[1:]]
    hist = fn.live.history
    assert sorted((r[0], int(r[1]), int(r[4])) for r in rows) == sorted(
        (k, i + 1, int(x)) for k, occ in hist.occurrences.items()
        for i, (_, ls) in enumerate(occ) for x in ls)
    assert any(r[7] == "truncated" for r in rows)

    # the checkpoint hooks keep the history; a checkpoint without it does not resume silently
    fn.save(tmp_path / "ckpt/generate_rollout")
    again = run.build(a)
    again.load(tmp_path / "ckpt/generate_rollout")
    assert again.live.history.to_json() == hist.to_json()
    with pytest.raises(FileNotFoundError, match="no length history"):
        again.load(tmp_path / "empty")


def test_a_step_whose_tags_are_lost_stops_the_run(miles, run, monkeypatch):
    """A payload path that drops ``custom_params`` (a Miles fork's, say) makes every engine run
    SGLang's default with every check of the launch passing; the step's own check stops the run
    at the first step, after logging it."""

    async def drop(input, url=None):
        params = {k: v for k, v in input.sampling_params.items() if k != "custom_params"}
        return await miles.single_turn.generate(
            dataclasses.replace(input, sampling_params=params), url)

    with miles.registry.temporary("fake.drop", drop):
        monkeypatch.setenv(miles.ours.GENERATE_ENV, "fake.drop")
        fn = run.build(run.args())
        with pytest.raises(RuntimeError, match="saw none of its 4 tagged requests"):
            run.step(fn, 0)
    rec = json.loads((run.log / STEPS_LOG).read_text())
    assert [e["in_step"]["tagged"] for e in rec["engines"]] == [0, 0] and len(rec["errors"]) == 2


def test_refills_run_untagged_and_low_concurrency_fails(miles, run):
    dropped = []

    def drop_one(args, samples, **kwargs):  # drops the first group of PROMPTS[1], once
        drop = samples[0].prompt == PROMPTS[1] and not dropped
        dropped.extend([1] if drop else [])
        return not drop

    with miles.registry.temporary("fake.drop_one", drop_one):
        fn = run.build(run.args("--dynamic-sampling-filter-path", "fake.drop_one"))
        out = run.step(fn, 0)
    rec = json.loads((run.log / STEPS_LOG).read_text().splitlines()[-1])
    assert dropped and rec["refill_groups"] == 4  # Miles pulls one more batch's worth
    untagged = [p for u, p in run.engines.generates() if u == f"{ROUTER}/generate"]
    assert untagged and all("custom_params" not in p["sampling_params"] for p in untagged)
    kept = {g[0].prompt for g in out.samples}
    assert PROMPTS[1] not in kept and len(out.samples) == 4
    assert fn.live.history.n_steps == 1

    fn = run.build(run.args("--sglang-server-concurrency", "3"))  # 3 x 2 engines < 8
    with pytest.raises(ValueError, match="sglang-server-concurrency"):
        run.step(fn, 0)


def test_recipe_switch(miles, run, tmp_path, monkeypatch):
    """The recipe's --rollout-scheduler: 'default' adds nothing; a label adds our flags and
    environment (the engines' plugin directory and settings, the rollout function's settings)."""
    path = ROOT / "recipes/moonlight_gsm8k/run_moonlight_16b_a3b_gsm8k_colocate.py"
    spec = importlib.util.spec_from_file_location("moonlight_recipe", path)
    recipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipe)
    (tmp_path / "train.jsonl").write_text("{}\n" * 600)
    monkeypatch.setenv("ROLLOUT_SCHED_ARRIVAL_TIMEOUT", "5")
    monkeypatch.delenv("SGLANG_PLUGINS", raising=False)

    def setup(scheduler: str, **kw):
        a = recipe.ScriptArgs(model_dir=str(tmp_path), data_dir=str(tmp_path), num_nodes=2,
                              output_dir=str(tmp_path / "run"), rollout_scheduler=scheduler, **kw)
        return recipe._blocks(a), recipe._environment(a)

    monkeypatch.setenv("ROLLOUT_SCHED_GENERATE", "record_routing.generate")  # an earlier run's
    blocks, env = setup("default")
    assert "rollout_scheduler" not in blocks and not any("ROLLOUT_SCHED" in k for k in env)
    assert "rollout_sched" not in env["PYTHONPATH"] and "rollout_sched" not in json.dumps(blocks)

    blocks, env = setup("ours")
    flags = blocks["rollout_scheduler"]
    assert flags[flags.index("--rollout-function-path") + 1] == \
        f"{miles.ours.__name__}.LiveRolloutFn"
    assert flags[flags.index("--custom-generate-function-path") + 1] == miles.ours.GENERATE_PATH
    assert flags[flags.index("--sglang-server-concurrency") + 1] == "2048"  # 256 x 8
    assert flags[flags.index("--sglang-max-running-requests") + 1] == "512"
    a = run.args(*flags)  # Miles takes them all, as SGLang server args where they are
    assert a.sglang_server_concurrency == 2048
    assert {k: a.sglang.common_value(k) for k in (
        "enable_priority_scheduling", "disable_priority_preemption", "max_running_requests",
        "cuda_graph_max_bs_decode", "radix_eviction_policy")} == {
        "enable_priority_scheduling": True, "disable_priority_preemption": True,
        "max_running_requests": 512, "cuda_graph_max_bs_decode": 512,
        "radix_eviction_policy": "priority"}
    paths = env["PYTHONPATH"].split(":")
    assert str(ROOT / "src") in paths and str(recipe._SCHED_PLUGIN) in paths
    assert env[protocol.PATCH_ENV] == "1" and env["ROLLOUT_SCHED_LABEL"] == OURS
    assert env["ROLLOUT_SCHED_LOG_DIR"] == str(tmp_path / "run/rollout_sched")
    assert env[protocol.ARRIVAL_TIMEOUT_ENV] == "5" and "SGLANG_PLUGINS" not in env
    assert env["ROLLOUT_SCHED_GENERATE"] == ""  # Miles' single_turn, whatever the shell had
    # decode graphs for the most requests one engine gets: 3 of 5 groups of 8
    flags = setup("ours", rollout_batch_size=5)[0]["rollout_scheduler"]
    assert flags[flags.index("--sglang-cuda-graph-max-bs-decode") + 1] == "24"

    blocks, env = setup(OURS.replace("keep=1", "keep=0"), record_routing=True,
                        save_rollout_data=True)
    assert "--sglang-radix-eviction-policy" not in blocks["rollout_scheduler"]
    assert "record_routing.generate" not in blocks["rollout"]  # ours sends its requests
    assert env["ROLLOUT_SCHED_GENERATE"] == "record_routing.generate"
    monkeypatch.setenv("SGLANG_PLUGINS", "smg-servicer")
    assert setup("ours")[1]["SGLANG_PLUGINS"] == "smg-servicer,rollout_sched"
    for bad in (BASELINE, OURS.replace("split=dataset", "split=deal")):
        with pytest.raises(ValueError):
            setup(bad)
