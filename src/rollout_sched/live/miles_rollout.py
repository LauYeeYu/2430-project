"""Our design inside Miles' RL loop: the rollout function and generate function that run in Miles'
rollout process (the ``RolloutExecutor`` actor), on top of ``live.rollout``. With the engine
plugin (``engine_patch``) on every SGLang engine, a live run selects them with

    --rollout-function-path rollout_sched.live.miles_rollout.LiveRolloutFn
    --custom-generate-function-path rollout_sched.live.miles_rollout.generate

(``recipes/moonlight_gsm8k``: ``--rollout-scheduler``). ``LiveRolloutFn`` is Miles'
``InferenceRolloutFn`` except that each training step it pulls the batch itself (one
``get_samples(--rollout-batch-size)``), plans and tags it and prefills its prompts
(``LiveRollout.prepare``), runs Miles' own step on a data source that hands out the planned batch
(``LiveStep.get_samples``), and records and logs the finished batch (``LiveRollout.finish``).
Running Miles' own ``_call_train`` keeps the rest of the step as the team's Miles fork does it.
``generate`` sends a tagged sample straight to its engine (``<url>/generate``, bypassing the
router) with the plan's ``custom_params`` added to its sampling parameters; an untagged one (a
group pulled to replace a dropped one) is sent exactly as Miles would send it, through the router,
and our engines run it last (``protocol``). Prompts, sampling and the training batch (Miles sorts
it by sample index) are unchanged.

``LiveRolloutFn`` refuses the Miles settings under which the step would not be the planned batch
(``--partial-rollout``, an over-sampling batch other than the rollout batch, sample-level
submission), Miles' fault tolerance (it takes a failed engine out of the router, which our
requests bypass), and, under ``keep=1``, a namespaced radix cache (every sample's cache key then
carries its rollout call, so the prefilled prompts would serve none of them).

Settings come from the environment, which the recipe sets for every Ray actor (as it does for the
engines' plugin): ``rollout.LABEL_ENV`` (default ``rollout.OURS``), ``rollout.LOG_DIR_ENV``
(required) and ``rollout.GENERATE_ENV`` (resolved at construction, so a bad value stops the
launch instead of failing every request). Miles' hook flags (``add_arguments`` on the function)
work for a rollout-function class in public Miles 863ec92c28, but only since 2026-10-24
(c5c04f9c93); the team's fork predates 2026-11-06 and its argument handling differs, and a flag
it does not know stops the launch.

The length history persists through Miles' ``save``/``load`` hooks, which Miles calls with the
checkpoint's ``rollout/<id>/generate_rollout`` directory; without it, a resumed run would restart
at epoch 1 (no ranking, the first epoch's reservation).
"""

import dataclasses
import functools
import inspect
import logging
import os
import time
from pathlib import Path

from miles.rollout.base_types import (
    GenerateFnInput,
    GenerateFnOutput,
    RolloutFnConstructorInput,
    RolloutFnTrainInput,
    RolloutFnTrainOutput,
)
from miles.rollout.generate_utils.generate_endpoint_utils import compute_prompt_ids_from_sample
from miles.rollout.inference_rollout.inference_rollout_common import InferenceRolloutFn
from miles.rollout.inference_rollout.inference_rollout_train import get_worker_urls
from miles.utils.function_registry import load_function
from miles.utils.http_utils import get, post

from rollout_sched.live import protocol
from rollout_sched.live.history import LiveHistory
from rollout_sched.live.rollout import (
    GENERATE_ENV,
    HISTORY_FILE,
    LABEL_ENV,
    LOG_DIR_ENV,
    OURS,
    LiveRollout,
    LiveStep,
)

logger = logging.getLogger(__name__)

GENERATE_PATH = f"{__name__}.generate"
SINGLE_TURN = "miles.rollout.generate_hub.single_turn.generate"


@functools.cache
def _inner(path: str):
    return load_function(path)


async def generate(input: GenerateFnInput, url: str | None = None) -> GenerateFnOutput:
    """Miles' generate function (``GENERATE_ENV``, default single_turn): for a tagged sample, with
    the tag's ``custom_params`` and at its engine's URL; for an untagged one, unchanged."""
    inner = _inner(os.environ.get(GENERATE_ENV) or SINGLE_TURN)
    tag = (input.sample.metadata or {}).get(protocol.SAMPLE_TAG)
    if tag is None:
        return await inner(input, url)
    params = input.sampling_params
    params = {**params, "custom_params": {**(params.get("custom_params") or {}),
                                          **tag["custom_params"]}}
    return await inner(dataclasses.replace(input, sampling_params=params),
                       f"{tag['url']}/generate")


class LiveRolloutFn(InferenceRolloutFn):
    """``InferenceRolloutFn`` running our design (module docstring)."""

    def __init__(self, input: RolloutFnConstructorInput):
        super().__init__(input)
        args = input.args
        path = getattr(args.custom_generate_function_path, "path",
                       args.custom_generate_function_path)
        if path != GENERATE_PATH:
            raise ValueError(f"--custom-generate-function-path is {path}, not {GENERATE_PATH}: "
                             f"the tags would never reach the engines (chain another generate "
                             f"function through {GENERATE_ENV})")
        if args.partial_rollout:
            raise ValueError("--partial-rollout resumes samples in later steps, with stale tags")
        if args.over_sampling_batch_size != args.rollout_batch_size:
            raise ValueError("the live scheduler plans one batch of --rollout-batch-size groups; "
                             "--over-sampling-batch-size must equal it")
        # getattr: flags the team's older Miles fork may not have, and then does not use
        if (getattr(args, "rollout_submission_granularity", None) or "group") != "group":
            raise ValueError("--rollout-submission-granularity sample pulls another batch once "
                             "any group's worth of samples finishes; the live scheduler plans "
                             "one batch per step (group)")
        if getattr(args, "use_fault_tolerance", False):
            raise ValueError("--use-fault-tolerance takes a failed engine out of the router, "
                             "but the live scheduler sends each request to its engine directly")
        chained = os.environ.get(GENERATE_ENV) or SINGLE_TURN
        try:  # Miles skips (and replaces) a group whose request raises: a bad value would spin
            inspect.signature(_inner(chained)).bind(None, None)
        except (ImportError, AttributeError, TypeError, ValueError) as e:
            raise ValueError(f"{GENERATE_ENV}={chained!r} is not a generate function that takes "
                             "(input, url), as Miles' single_turn does") from e
        if not os.environ.get(LOG_DIR_ENV):
            raise ValueError(f"set {LOG_DIR_ENV} to the directory for the step log and history")
        self.live = LiveRollout(os.environ.get(LABEL_ENV) or OURS, os.environ[LOG_DIR_ENV])
        if self.live.c["keep"] == "1" and getattr(args, "namespaced_radix_cache", False):
            raise ValueError("--namespaced-radix-cache gives each sample a cache key (extra_key) "
                             "that the prompts prefilled for keep=1 do not have")
        logger.info("rollout_sched: live scheduler %s, log %s, generate %s", self.live.label,
                    self.live.log_dir, chained)

    async def _call_train(self, input: RolloutFnTrainInput) -> RolloutFnTrainOutput:
        args, source = self.state.args, self.data_source
        groups = source.get_samples(args.rollout_batch_size)
        urls = sorted(await get_worker_urls(args))  # a stable engine index
        step = await self.live.prepare(
            input.rollout_id, groups,
            [compute_prompt_ids_from_sample(self.state, g[0]) for g in groups], urls,
            self.state.sampling_params["max_new_tokens"], args.sglang_server_concurrency, get,
            post, source.get_samples)
        # The rest is Miles' own step, reading its groups from the plan.
        self.data_source = _StepSource(step, source)
        t0 = time.perf_counter()
        try:
            output = await super()._call_train(input)
        finally:
            self.data_source = source
        # Miles' own epoch (1-based, after the batch): the plan's, unless the history was lost (a
        # resume without it) or the batch straddles two epochs
        epoch = getattr(source, "epoch_id", None)
        rec = await self.live.finish(step, output.samples, time.perf_counter() - t0, get,
                                     dataset_epoch=None if epoch is None else epoch + 1)
        if epoch is not None and epoch + 1 != rec["epoch"]:
            logger.warning("rollout_sched: step %d planned as epoch %d in Miles' epoch %d",
                           input.rollout_id, rec["epoch"], epoch + 1)
        return output

    def save(self, directory: Path) -> None:
        super().save(directory)
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.live.save(Path(directory) / HISTORY_FILE)

    def load(self, directory: Path) -> None:
        super().load(directory)
        self._load_history(directory)

    def drop_saved_in_flight(self, directory: Path) -> None:
        # Miles restarts the data, not the prompts: their lengths stay valid.
        super().drop_saved_in_flight(directory)
        self._load_history(directory)

    def _load_history(self, directory: Path) -> None:
        path = Path(directory) / HISTORY_FILE
        if not path.is_file():
            raise FileNotFoundError(f"{path}: the checkpoint has no length history (saved without "
                                    "the live scheduler?); resuming would restart at epoch 1")
        self.live.history = LiveHistory.load(path)
        logger.info("rollout_sched: loaded the history of %d steps from %s",
                    self.live.history.n_steps, path)


class _StepSource:
    """The data source as Miles' step sees it: ``LiveStep.get_samples``, the rest the source's."""

    def __init__(self, step: LiveStep, source):
        self.step, self.source = step, source

    def get_samples(self, n: int) -> list[list]:
        return self.step.get_samples(n)

    def __getattr__(self, name: str):
        return getattr(self.source, name)
