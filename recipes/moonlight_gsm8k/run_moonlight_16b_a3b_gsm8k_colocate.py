"""Moonlight-16B-A3B GRPO on GSM8K, colocated on two four-H100 nodes (port of recipes/qwen3_30b_a3b_gsm8k_colocate).

Same hyperparameters and layout as the Qwen3-30B-A3B colocated recipe (lr 1e-6, GRPO eps 0.2/0.28, 256 prompts x 8
samples per step, GBS 2048, 7424 GSM8K prompts, max_tokens_per_gpu 32768, no evaluation), except:
  - model: moonshotai/Moonlight-16B-A3B (DeepSeek-V3 layout, MLA, 64 experts top-6 + 2 shared), model args in
    moonlight-16B-A3B.py next to this file (Miles ships none); the tokenizer needs trust_remote_code (tiktoken)
  - responses capped at 1024 tokens (was 4096) for faster rollouts
  - GPU Adam (distributed, fp32 state): ~2.2B parameters per GPU fit in ~37 GB with weights and grads;
    --cpu-adam restores the Qwen recipe's CPU offload
  - no --attention-backend flash (unsupported for MLA; Megatron picks the backend)
  trainer  TP4 x DP2 for attention, EP8 x ETP1 for the 64 experts
  rollout  two SGLang engines of TP4 x EP4, one per node (DP2 across engines)
  memory   the trainer stays resident between steps (--no-offload-train); SGLang frees its KV cache and CUDA graphs
           while training (--offload-rollout-level kv_cache) and keeps 0.42 of each GPU; --offload-trainer restores
           full offload of both sides with SGLang at 0.7 (untested in a full pipeline run)
Requires prepared GSM8K JSONL, HF weights and a converted Megatron checkpoint (--mode convert).
Training requires an already joined Ray cluster (MILES_SCRIPT_EXTERNAL_RAY=1).
Example: python run_moonlight_16b_a3b_gsm8k_colocate.py --mode plan --num-nodes 2
"""

import hashlib
import json
import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import typer
from miles.utils.external_utils import command_utils as U
from miles.utils.external_utils import model_args_utils
from miles.utils.external_utils.command_utils.ray_backend.backend import RayCommandBackend
from miles.utils.external_utils.model_args_utils import load_model_args

MEGATRON_MODEL_TYPE = 'moonlight-16B-A3B'
# Miles reads model args from its scripts/models/<type>.py; Moonlight's live next to this recipe instead.
model_args_utils._MODEL_SCRIPT_DIR = Path(__file__).resolve().parent
NUM_EXPERTS, NUM_LAYERS = 64, 27
# Colocation needs the synchronous loop: train_async.py accepts --colocate only with --fully-async.
TRAIN_SCRIPT = 'train.py'
# Storage comes from config.sh (MODELS_DIR, DATA_DIR, RUNS_DIR; container.sh passes them into the container).
_REPO = Path(__file__).resolve().parents[2]
# Our rollout scheduler (--rollout-scheduler): its package and the directory that registers its SGLang plugin.
_SCHED_SRC = _REPO / 'src'
_SCHED_PLUGIN = Path(__file__).resolve().parent / 'sglang_plugin'


def _env_dir(name: str, *parts: str) -> str:
    return str(Path(os.environ[name], *parts)) if os.environ.get(name) else ''


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    mode: Literal['plan', 'train', 'convert'] = 'plan'
    model_name: Literal['Moonlight-16B-A3B', 'Moonlight-16B-A3B-Instruct'] = 'Moonlight-16B-A3B'
    model_dir: str = _env_dir('MODELS_DIR')
    data_dir: str = _env_dir('DATA_DIR')
    output_dir: str = _env_dir('RUNS_DIR', 'moonlight-16b-a3b-gsm8k-colocate')
    megatron_path: str = str(Path(U.repo_base_dir).parent / 'Megatron-LM')
    num_gpus_per_node: int = 4
    tensor_parallel_size: int = 4
    context_parallel_size: int = 1
    expert_parallel_size: int = 8
    rollout_gpus_per_engine: int = 4
    # SGLang expert parallelism inside each engine; must equal its TP size (the engine's GPU count).
    rollout_expert_parallel_size: int = 4
    num_rollout: int = 100
    # 0 = run --num-rollout steps; a positive value overrides it. The launcher's epochs mode passes 6.
    num_epochs: int = 0
    rollout_batch_size: int = 256
    samples_per_prompt: int = 8
    # Qwen recipe: 4096. Capped at 1024 for faster rollouts.
    max_response_len: int = 1024
    max_prompt_len: int = 1024
    # Per CP rank: a micro-batch holds up to max_tokens_per_gpu * CP tokens. Upstream's TP4 value; under sequence
    # parallelism each GPU keeps 8192 tokens of activations.
    max_tokens_per_gpu: int = 32768
    # -1 = one checkpoint per epoch, at each epoch's last step (interval = steps per epoch, which Miles' own
    # epoch-end trigger matches); 0 = no checkpoints; n > 0 = every n steps plus every epoch end.
    save_interval: int = -1
    # Each checkpoint is ~210 GB (bf16 weights plus fp32 Adam state); only the latest epoch's is kept:
    # presave_prune.py deletes the previous one just before every save; the watcher also keeps only this many.
    keep_checkpoints: int = 1
    # Drop the training set's trailing rows so it is a whole number of rollout batches (clean epoch boundaries).
    trim_dataset_to_batch: bool = True
    # SGLang's static share (weights + KV cache) of each GPU; <= 0 picks 0.42 with the resident trainer (room for
    # Megatron's ~38 GB during rollouts; ~26 GB of KV, ~840K tokens per engine) and 0.7 with --offload-trainer.
    sglang_memory_fraction: float = -1.0
    # Default: the trainer stays on the GPUs (--no-offload-train) and SGLang frees only its KV cache and CUDA graphs
    # while training (--offload-rollout-level kv_cache), skipping the per-step trainer sleep/wake and NCCL rebuilds.
    # --offload-trainer restores Miles' colocate default: both sides offload completely.
    offload_trainer: bool = False
    # Space-separated; empty keeps the model default (the Base model stops only on <|endoftext|>).
    stop_token_ids: str = ''
    # Dump every rollout batch (prompts, responses, lengths, rewards) to <output>/rollout_data/<rollout_id>.pt.
    save_rollout_data: bool = False
    # Record each training token's routed experts (uint8 [tokens, layers, 6]) into the rollout dumps' sample metadata,
    # without routing replay: record_routing.py + record_routing_sglang.yaml. Needs --save-rollout-data.
    record_routing: bool = False
    # Engines snapshot their startup weights, randomize them, and compare after the first update.
    check_weight_update_equal: bool = False
    exit_after_first_weight_update: bool = False
    enable_thinking: bool = False
    resume: bool = False
    enable_wandb: bool = False
    # Extra Miles/Megatron arguments appended verbatim (shlex-split), e.g. the PyTorch profiler options.
    extra_train_args: str = ''
    # Offload Adam to the CPU as the Qwen3-30B recipe does (default: Adam state on the GPUs).
    cpu_adam: bool = False
    # The KL term has coefficient 0 (it never reaches the loss or the advantages); --use-kl-loss only logs
    # train/kl_loss, at the cost of a reference model and its log-prob pass every step. Drop it (profile/replay runs).
    drop_kl_metric: bool = False
    # Activation recomputation: 'full' (every layer, the default), 'none', or a comma-separated list of Megatron
    # selective modules (e.g. 'moe_act,layernorm,mla_up_proj'). Math is unchanged; only memory and time differ.
    recompute: str = 'full'
    # Dynamic expert relocation (expert_reloc plugin, src/expert_reloc of this repo): before every
    # weight update the trainer re-places each MoE layer's experts across its 8 GPUs from an exponentially decaying
    # average of past steps' cross-node traffic and moves their weights and Adam state; SGLang keeps the original
    # layout. '' = off; 'ema' = online relocation; 'static' = only --expert-reloc-init; 'off' = plugin loaded, no moves.
    # Tunables pass through as EXPERT_RELOC_* environment variables (see miles_plugin.py). Needs --drop-kl-metric.
    expert_reloc: str = ''
    # Initial placement JSON ({"physical_to_logical_map": ...}) or random:<seed>, applied before the first update.
    expert_reloc_init: str = ''
    expert_reloc_src: str = str(_REPO / 'src')
    # Rollout scheduling. 'default': Miles and SGLang as they are (the Baseline; nothing below changes). 'ours' or a
    # fleet label (rollout_sched.live.plan.check_label, e.g. an ablation): our design, run by the rollout function
    # rollout_sched.live.miles_rollout.LiveRolloutFn and an SGLang plugin in every engine (sglang_plugin/); per-step
    # log, length history and engine events under <output>/rollout_sched/. The Baseline needs no
    # --sglang-max-running-requests: Miles' client lets 512 requests per engine be in flight
    # (--sglang-server-concurrency 512 x 2 engines, spread by the cache_aware router), so it runs near 512 per engine.
    rollout_scheduler: str = 'default'

    def __post_init__(self):
        for name in ('model_dir', 'data_dir', 'output_dir'):
            if not getattr(self, name):
                raise ValueError(f'--{name.replace("_", "-")} is empty: set it or MODELS_DIR / DATA_DIR / RUNS_DIR')
        if self.num_nodes != 2 or self.num_gpus_per_node != 4:
            raise ValueError('This recipe requires exactly two nodes with four GPUs each')
        train_gpus = self.num_nodes * self.num_gpus_per_node
        if train_gpus % (self.tensor_parallel_size * self.context_parallel_size):
            raise ValueError('TP x CP must divide the trainer GPUs')
        if self.num_gpus_per_node % (self.tensor_parallel_size * self.context_parallel_size):
            raise ValueError('TP x CP groups must fit wholly inside one node')
        if train_gpus % self.expert_parallel_size or NUM_EXPERTS % self.expert_parallel_size:
            raise ValueError(f'EP must divide both the trainer GPUs and the {NUM_EXPERTS} experts')
        if self.num_gpus_per_node % self.rollout_gpus_per_engine:
            raise ValueError('Rollout engines must fit wholly inside one node')
        if self.rollout_expert_parallel_size != self.rollout_gpus_per_engine or \
                NUM_EXPERTS % self.rollout_expert_parallel_size:
            raise ValueError(f'Rollout EP must equal the engine GPU count and divide the {NUM_EXPERTS} experts')
        if self.max_tokens_per_gpu * self.context_parallel_size < self.max_prompt_len + self.max_response_len:
            raise ValueError('Token budget must fit at least one complete sequence')
        if self.record_routing and not self.save_rollout_data:
            raise ValueError('--record-routing stores routing in the rollout dumps: add --save-rollout-data')
        if self.expert_reloc not in ('', 'ema', 'static', 'off'):
            raise ValueError('--expert-reloc must be empty, ema, static or off')
        if self.expert_reloc and not self.drop_kl_metric:
            raise ValueError('--expert-reloc needs --drop-kl-metric (a reference model would keep the original layout)')
        if self.expert_reloc and self.cpu_adam:
            raise ValueError('--expert-reloc is untested with --cpu-adam')
        if self.num_epochs < 0:
            raise ValueError('num_epochs must be nonnegative')
        if self.num_rollout < 1 or self.rollout_batch_size < 1 or self.samples_per_prompt < 2:
            raise ValueError('GRPO needs positive rollout counts and at least two samples per prompt')
        _scheduler(self)  # fails at launch for a label the live scheduler does not run


class _AllocationRayBackend(RayCommandBackend):
    def _clean_up_previous_run(self, external_ray: bool) -> None:
        # The Slurm adapter owns and terminates only its own Ray job steps.
        # Upstream cleanup uses broad pkill patterns; do not run those here.
        if not external_ray:
            raise RuntimeError('Use launch_slurm.py to create an allocation-scoped external Ray cluster')


def _source_prompts(args: ScriptArgs) -> Path:
    return Path(args.data_dir) / 'train.jsonl'


def _source_rows(args: ScriptArgs) -> int:
    with _source_prompts(args).open('rb') as f:
        return sum(1 for _ in f)


def _train_rows(args: ScriptArgs) -> int:
    """Rows used for training: the whole set, or its largest whole number of rollout batches."""
    total = _source_rows(args)
    return total - total % args.rollout_batch_size if args.trim_dataset_to_batch else total


def _train_prompts(args: ScriptArgs) -> Path:
    if _train_rows(args) == _source_rows(args):
        return _source_prompts(args)
    return Path(args.output_dir) / 'data' / _source_prompts(args).name


def _write_train_inputs(args: ScriptArgs) -> None:
    """Write the trimmed prompt file and the watcher's retention policy into the output directory."""
    if (target := _train_prompts(args)) != _source_prompts(args):
        target.parent.mkdir(parents=True, exist_ok=True)
        with _source_prompts(args).open('rb') as src, target.open('wb') as dst:
            for i, line in enumerate(src):
                if i >= _train_rows(args):
                    break
                dst.write(line)
    Path(args.output_dir, 'retention.json').write_text(json.dumps({'keep_checkpoints': args.keep_checkpoints}) + '\n')


def _sglang_fraction(args: ScriptArgs) -> float:
    if args.sglang_memory_fraction > 0:
        return args.sglang_memory_fraction
    return 0.7 if args.offload_trainer else 0.42


def _recompute_args(recompute: str) -> list[str]:
    if recompute == 'full':
        return shlex.split('--recompute-granularity full --recompute-method uniform --recompute-num-layers 1')
    if recompute == 'none':
        return []
    return ['--recompute-granularity', 'selective', '--recompute-modules', *recompute.split(',')]


def _scheduler(args: ScriptArgs) -> dict | None:
    """--rollout-scheduler parsed (its label under 'label'), or None for 'default'."""
    if args.rollout_scheduler == 'default':
        return None
    if str(_SCHED_SRC) not in sys.path:
        sys.path.insert(0, str(_SCHED_SRC))
    from rollout_sched.live.plan import check_label
    from rollout_sched.live.rollout import OURS

    label = OURS if args.rollout_scheduler == 'ours' else args.rollout_scheduler
    c = check_label(label)
    if c is None:
        raise ValueError(f'--rollout-scheduler {label} is the Baseline: use default')
    return {**c, 'label': label}


def _scheduler_args(args: ScriptArgs, c: dict) -> list[str]:
    """Miles and SGLang flags of our design (replay_run.Launch's server settings, as a live run needs them)."""
    step = args.rollout_batch_size * args.samples_per_prompt
    engines = args.num_nodes * args.num_gpus_per_node // args.rollout_gpus_per_engine
    # the most requests one engine gets: split=dataset deals whole groups in np.array_split blocks
    per_engine = -(-args.rollout_batch_size // engines) * args.samples_per_prompt
    return [
        '--rollout-function-path', 'rollout_sched.live.miles_rollout.LiveRolloutFn',
        '--custom-generate-function-path', 'rollout_sched.live.miles_rollout.generate',
        # Every request of a step in flight at once (Miles' client allows this many per engine); a smaller limit
        # admits them first come, first served and overrides the priorities.
        '--sglang-server-concurrency', str(step),
        # Priorities order every fleet label's admission (rank=0: dataset order), as in the replay.
        '--sglang-enable-priority-scheduling', '--sglang-disable-priority-preemption',
        '--sglang-max-running-requests', c['cap'],
        # graphs=all: decode CUDA graphs for every batch that can run (SGLang's own default here is also 512);
        # the rollout function checks it before every step.
        '--sglang-cuda-graph-max-bs-decode', str(min(int(c['cap']), per_engine)),
        *(['--sglang-radix-eviction-policy', 'priority'] if c['keep'] == '1' else []),
    ]


def _scheduler_env(args: ScriptArgs, c: dict) -> dict[str, str]:
    """Environment of every Ray actor for our design: the rollout function's settings and the engines' plugin.
    SGLang loads every plugin it finds while SGLANG_PLUGINS is unset, so it is left alone unless already set.
    SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION needs no start value: with clip=emean every request carries its
    reservation, and clip=stock is SGLang's default. The generate function is always set ('': Miles'
    single_turn), so that a value left in the launch shell, which container.sh passes on, never selects it."""
    from rollout_sched.live import protocol
    from rollout_sched.live import rollout as live

    out = Path(args.output_dir) / 'rollout_sched'
    own = {protocol.PATCH_ENV: '1', protocol.EVENTS_DIR_ENV: str(out / 'engines'),
           live.LABEL_ENV: c['label'], live.LOG_DIR_ENV: str(out),
           live.GENERATE_ENV: 'record_routing.generate' if args.record_routing else '',
           **({'SGLANG_PLUGINS': f'{plugins},{protocol.PLUGIN_NAME}'}
              if (plugins := os.environ.get('SGLANG_PLUGINS')) else {})}
    # other settings (e.g. ROLLOUT_SCHED_ARRIVAL_TIMEOUT) pass through from the launch environment
    return {**{k: v for k, v in os.environ.items() if k.startswith('ROLLOUT_SCHED_') and k not in own}, **own}


def _blocks(args: ScriptArgs) -> dict[str, list[str]]:
    model = Path(args.model_dir) / args.model_name
    reference = Path(args.model_dir) / f'{args.model_name}_torch_dist'
    checkpoints = str(Path(args.output_dir) / 'checkpoints')
    interval = _train_rows(args) // args.rollout_batch_size if args.save_interval < 0 else args.save_interval
    ckpt = ['--hf-checkpoint', str(model), '--ref-load', str(reference),
            *(['--save', checkpoints, '--save-interval', str(interval),
               '--data-source-path', 'presave_prune.PruneBeforeSaveDataSource'] if interval > 0 else [])]
    if args.resume:
        ckpt += ['--load', checkpoints]
    sched = _scheduler(args)
    return {
        'checkpoint': ckpt,
        'rollout': [
            '--prompt-data', str(_train_prompts(args)), '--input-key', 'messages',
            '--label-key', 'label', '--apply-chat-template',
            '--apply-chat-template-kwargs', json.dumps({'enable_thinking': args.enable_thinking}),
            '--rollout-shuffle', '--rm-type', 'math',
            *(['--rollout-stop-token-ids', *args.stop_token_ids.split()] if args.stop_token_ids else []),
            *(['--num-epoch', str(args.num_epochs)] if args.num_epochs else ['--num-rollout', str(args.num_rollout)]),
            '--rollout-batch-size', str(args.rollout_batch_size),
            '--n-samples-per-prompt', str(args.samples_per_prompt),
            '--rollout-max-prompt-len', str(args.max_prompt_len),
            '--rollout-max-response-len', str(args.max_response_len),
            '--rollout-temperature', '1',
            '--global-batch-size', str(args.rollout_batch_size * args.samples_per_prompt),
            '--balance-data',
            *(['--save-debug-rollout-data', str(Path(args.output_dir) / 'rollout_data/{rollout_id}.pt')]
              if args.save_rollout_data else []),
            # with our scheduler, its generate function sends record_routing's requests (_scheduler_env)
            *(['--custom-generate-function-path', 'record_routing.generate'] if args.record_routing and not sched
              else []),
            *(['--sglang-config', str(Path(__file__).resolve().with_name('record_routing_sglang.yaml'))]
              if args.record_routing else []),
        ],
        # No evaluation: without --eval-interval Miles never runs eval rollouts.
        'parallelism': shlex.split(
            f'--tensor-model-parallel-size {args.tensor_parallel_size} --sequence-parallel '
            f'--pipeline-model-parallel-size 1 --context-parallel-size {args.context_parallel_size} '
            f'--expert-model-parallel-size {args.expert_parallel_size} --expert-tensor-parallel-size 1 '
            f'--use-dynamic-batch-size --max-tokens-per-gpu {args.max_tokens_per_gpu}'
        ) + _recompute_args(args.recompute),
        'grpo': shlex.split(
            '--advantage-estimator grpo '
            + ('' if args.drop_kl_metric else '--use-kl-loss --kl-loss-coef 0.00 --kl-loss-type low_var_kl ')
            + '--entropy-coef 0.00 --eps-clip 0.2 --eps-clip-high 0.28'
        ),
        'optimizer': shlex.split(
            '--optimizer adam --lr 1e-6 --lr-decay-style constant '
            '--weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 --use-precision-aware-optimizer'
            # EP8 on 8 GPUs leaves expert DP at 1, so each GPU holds the fp32 Adam state of its ~1.8B expert
            # parameters (plus ~0.2B dense, sharded over DP2): ~24 GB, which fits on the GPU at this size.
        ) + (['--optimizer-cpu-offload', '--overlap-cpu-optimizer-d2h-h2d'] if args.cpu_adam else []),
        'sglang': ['--rollout-num-gpus-per-engine', str(args.rollout_gpus_per_engine),
                   '--sglang-ep-size', str(args.rollout_expert_parallel_size),
                   '--sglang-mem-fraction-static', str(_sglang_fraction(args))],
        'logging': ['--use-tensorboard', '--tb-project-name', str(Path(args.output_dir) / 'tensorboard'),
                    '--tb-experiment-name', args.run_id],
        'misc': shlex.split(
            '--attention-dropout 0.0 --hidden-dropout 0.0 '
            '--accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 '
            f'--num-gpus-per-node {args.num_gpus_per_node} --seed 42'
        ),
        # Every GPU trains and then serves rollouts. The trainer stays resident; SGLang frees its KV cache while training.
        'placement': shlex.split(
            f'--actor-num-nodes {args.num_nodes} --actor-num-gpus-per-node {args.num_gpus_per_node} --colocate'
        ) + ([] if args.offload_trainer else ['--no-offload-train', '--offload-rollout-level', 'kv_cache']),
        'expert_reloc': ['--custom-megatron-init-path', 'expert_reloc.miles_plugin.install',
                         '--custom-megatron-before-train-step-hook-path', 'expert_reloc.miles_plugin.before_train_step']
        if args.expert_reloc else [],
        'weight_transfer': [
            *(['--check-weight-update-equal'] if args.check_weight_update_equal else []),
            *(['--debug-exit-after-first-weight-update'] if args.exit_after_first_weight_update else []),
        ],
        **({'rollout_scheduler': _scheduler_args(args, sched)} if sched else {}),
    }


def _environment(args: ScriptArgs) -> dict[str, str]:
    sched = _scheduler(args)
    # Direct NVLink mesh != NVSwitch: disable NVLS, retain ordinary NVLink P2P.
    return {'CUDA_DEVICE_MAX_CONNECTIONS': '1', 'NCCL_NVLS_ENABLE': '0', 'NCCL_IB_DISABLE': '0',
            'HF_HOME': str(Path(args.model_dir).parent / '.cache/huggingface'),
            'TENSORBOARD_DIR': str(Path(args.output_dir) / 'tensorboard'),
            # Ray workers import presave_prune from this directory (and expert_reloc from its source tree;
            # under --rollout-scheduler, rollout_sched and the dist-info that registers its SGLang plugin).
            'PYTHONPATH': os.pathsep.join(filter(None, [str(Path(__file__).resolve().parent),
                                                        args.expert_reloc_src if args.expert_reloc else None,
                                                        *([str(_SCHED_SRC), str(_SCHED_PLUGIN)] if sched else []),
                                                        os.environ.get('PYTHONPATH')])),
            **({'EXPERT_RELOC_MODE': args.expert_reloc,
                'EXPERT_RELOC_LOG_DIR': str(Path(args.output_dir) / 'expert_reloc'),
                **({'EXPERT_RELOC_INIT': args.expert_reloc_init} if args.expert_reloc_init else {}),
                **{k: v for k, v in os.environ.items()
                   if k.startswith('EXPERT_RELOC_') and k not in ('EXPERT_RELOC_MODE', 'EXPERT_RELOC_LOG_DIR',
                                                                  'EXPERT_RELOC_INIT')}}
               if args.expert_reloc else {}),
            **(_scheduler_env(args, sched) if sched else {}),
            **({name: os.environ[name] for name in
                ['NCCL_IB_HCA', 'NCCL_SOCKET_IFNAME', 'GLOO_SOCKET_IFNAME'] if name in os.environ})}


def _check_assets(args: ScriptArgs) -> None:
    model = Path(args.model_dir) / args.model_name
    data = [Path(args.data_dir) / 'train.jsonl', Path(args.data_dir) / 'test.jsonl',
            Path(args.data_dir) / 'manifest.json']
    required = [model / 'config.json',
                Path(args.model_dir) / f'{args.model_name}_torch_dist/latest_checkpointed_iteration.txt', *data]
    missing = [str(path) for path in required if not path.is_file()]
    if not list(model.glob('*.safetensors')):
        missing.append(str(model / '*.safetensors'))
    if missing:
        raise FileNotFoundError('Prepare the model, dataset, and converted checkpoint first: ' + ', '.join(missing))
    index = model / 'model.safetensors.index.json'
    if index.is_file():
        absent = [name for name in set(json.loads(index.read_text())['weight_map'].values())
                  if not (model / name).is_file()]
        if absent:
            raise FileNotFoundError(f'Missing model weight shards: {absent}')
    config = json.loads((model / 'config.json').read_text())
    if (config.get('num_hidden_layers'), config.get('hidden_size'), config.get('n_routed_experts'),
            config.get('num_experts_per_tok'), config.get('q_lora_rank')) != (NUM_LAYERS, 2048, NUM_EXPERTS, 6, None):
        raise ValueError('Model config does not match moonlight-16B-A3B.py')
    manifest = json.loads(Path(args.data_dir, 'manifest.json').read_text())
    for split, count in [('train', 7473), ('test', 1319)]:
        checksum = hashlib.sha256(Path(args.data_dir, f'{split}.jsonl').read_bytes()).hexdigest()
        if manifest['splits'][split] != {'rows': count, 'sha256': checksum}:
            raise ValueError(f'{split} dataset does not match the prepared manifest')
    if args.resume and not (Path(args.output_dir) / 'checkpoints/latest_checkpointed_iteration.txt').is_file():
        raise FileNotFoundError('--resume requires an existing output checkpoint tracker')
    if not args.resume and (Path(args.output_dir) / 'checkpoints/latest_checkpointed_iteration.txt').exists():
        raise FileExistsError('Output already contains checkpoints: use --resume or a fresh --output-dir')


@U.dataclass_cli
def main(args: ScriptArgs):
    os.environ.update(_environment(args))
    blocks = _blocks(args)
    tokens = [token for block in blocks.values() for token in block] + shlex.split(args.extra_train_args)
    if args.mode == 'plan':
        train_gpus = args.num_nodes * args.num_gpus_per_node
        print(json.dumps({'blocks': blocks, 'model_args': shlex.split(load_model_args(MEGATRON_MODEL_TYPE)),
                          'runtime_env': _environment(args),
                          'train_rows': _train_rows(args),
                          'steps_per_epoch': _train_rows(args) // args.rollout_batch_size,
                          'data_parallel_size': train_gpus // (args.tensor_parallel_size * args.context_parallel_size),
                          'expert_data_parallel_size': train_gpus // args.expert_parallel_size,
                          'command': shlex.join(['python', str(U.repo_base_dir / TRAIN_SCRIPT),
                                               *shlex.split(load_model_args(MEGATRON_MODEL_TYPE)), *tokens])},
                         indent=2))
        return
    if args.mode == 'convert':
        # convert_hf_to_torch_dist picks PP = world size (4) on its own; torch_dist is layout-independent.
        args.create_backend().convert_checkpoint(
            model_name=args.model_name, megatron_model_type=MEGATRON_MODEL_TYPE, num_gpus_per_node=4,
            dir_dst=args.model_dir, hf_checkpoint=str(Path(args.model_dir) / args.model_name),
            megatron_path=args.megatron_path,
        )
        return
    _check_assets(args)
    if os.environ.get('MILES_SCRIPT_EXTERNAL_RAY') != '1':
        raise RuntimeError('Training must be launched with launch_slurm.py --mode train')
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    _write_train_inputs(args)
    Path(args.output_dir, 'recipe.json').write_text(json.dumps(
        {'blocks': blocks, 'run_id': args.run_id, 'train_script': TRAIN_SCRIPT,
         'environment': _environment(args)}, indent=2) + '\n')
    if args.enable_wandb:
        tokens += shlex.split(U.get_default_wandb_args(__file__, run_id=args.run_id))
    _AllocationRayBackend(args).execute_train(
        train_args=shlex.join(tokens), num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=MEGATRON_MODEL_TYPE, megatron_path=args.megatron_path,
        extra_env_vars=_environment(args), job_lifetime='launcher', train_script=TRAIN_SCRIPT,
    )


if __name__ == '__main__':
    typer.run(main)
