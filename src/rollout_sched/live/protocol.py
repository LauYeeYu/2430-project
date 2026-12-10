"""What the rollout process tells each SGLang engine, and how the engine plugin is switched on.

Per request, the rollout process sends these keys in ``sampling_params.custom_params`` (SGLang
keeps ``custom_params`` on the scheduler's ``Req`` whether or not custom logit processors are
enabled). The plugin leaves a request without them to SGLang, so an engine launched as in the
Baseline runs unchanged even with the plugin installed. On an engine launched with our flags,
such a request (a group Miles pulls to replace a dropped one) gets SGLang's lowest priority under
``--enable-priority-scheduling`` (``-sys.maxsize - 1``: admitted after every tagged request, and
under ``--radix-eviction-policy priority`` its cache is evicted first) and reserves the clip the
last tagged request set.
"""

# Per-request keys in sampling_params.custom_params.
PRIORITY = "priority"  # int; larger runs first (SGLang's default sign). The plugin copies it to Req.priority.
FLOOR = "floor"  # int; Design 3's batch floor: admit fresh requests only when min(floor, waiting) of them fit
RESERVE = "reserve"  # int; Design 4's reservation per new request; the plugin sets SGLang's clip to it
STEP = "step"  # str; tag of the rollout step, shared by every request of that step on one engine
STEP_N = "step_n"  # int; how many requests of the step this engine gets (the arrival barrier waits for all)

# Design 6: each step's prompts are prefilled first (max_new_tokens=0) at this priority, above every
# request's own priority, so that SGLang's priority eviction drops outputs before prompts.
# Same value as perf.replay_run.PROMPT_PRIORITY.
PROMPT_PRIORITY = 2**30

# Key of the per-sample tag the rollout function stores in Miles' Sample.metadata (never reaches training).
SAMPLE_TAG = "rollout_sched"

# Engine plugin switches (environment of the SGLang server process).
# Entry-point name in group "sglang.srt.plugins". SGLang loads every plugin it finds while SGLANG_PLUGINS is
# unset or empty; once it is set, only those it lists (so append this name, never replace the list).
PLUGIN_NAME = "rollout_sched"
PATCH_ENV = "ROLLOUT_SCHED_PATCH"  # "1": the plugin patches this engine's scheduler; anything else: no-op
EVENTS_DIR_ENV = "ROLLOUT_SCHED_EVENTS_DIR"  # optional: TP rank 0 of each engine appends JSON-line events here
ARRIVAL_TIMEOUT_ENV = "ROLLOUT_SCHED_ARRIVAL_TIMEOUT"  # seconds an idle engine waits for a step's requests
ARRIVAL_TIMEOUT_DEFAULT = 10.0  # only a safety net for lost requests; logged whenever it fires

# Proof that the plugin runs: GET {engine}/server_info returns {"internal_states": [state, ...]}, one state per
# data-parallel rank (TP rank 0 of each answers), and the plugin adds state[STATUS_KEY] = {"installed": True, ...}
# (engine_patch.status). A missing key means the engine runs stock SGLang.
STATUS_KEY = "rollout_sched"
