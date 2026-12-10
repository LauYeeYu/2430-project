"""Persistent allocation-scoped conversion and multi-epoch training supervisor (two-node colocated Moonlight recipe)."""
import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job-id', required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--model-name', default='Moonlight-16B-A3B', choices=['Moonlight-16B-A3B', 'Moonlight-16B-A3B-Instruct'])
    p.add_argument('--num-epochs', type=int, default=6)
    p.add_argument('--num-rollout', type=int, default=None, help='Fixed step count; overrides --num-epochs')
    p.add_argument('--run-id', default='gsm8k-moonlight-16b-a3b-colocate')
    p.add_argument('--time-limit-hours', type=float, default=0, help='Stop training cleanly after this long')
    # Remaining arguments (e.g. --dataset dapo, --stop-token-ids) pass through to the recipe.
    a, recipe_args = p.parse_known_args()
    recipe = Path(__file__).resolve().parent
    models = Path(os.environ['MODELS_DIR'])  # config.sh; the recipe's default --model-dir
    logs = a.output_dir / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    wrapper = recipe / 'container.sh'
    state = a.output_dir / 'pipeline.json'
    def update(stage, **details):
        state.write_text(json.dumps({'stage': stage, 'job_id': a.job_id,
            'updated_utc': datetime.now(timezone.utc).isoformat(), **details}, indent=2))
        print(stage, details, flush=True)
    update('waiting_for_download')
    deadline = time.monotonic() + 3600
    while True:
        try:
            download = json.loads((logs / 'download.status.json').read_text())
        except (OSError, ValueError):
            download = {}
        if download.get('returncode') is not None:
            if download['returncode'] != 0 or download.get('stop_reason'):
                update('download_failed', status=download)
                return
            break
        if time.monotonic() > deadline:
            update('download_wait_timeout')
            return
        time.sleep(10)
    ray_logs = logs / ('ray-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    stages = [
        ('convert', [
            'srun', '--jobid', a.job_id, '--overlap', '--exact', '-N1', '-n1', '-c16', '--gres=gpu:4',
            'bash', str(wrapper), 'python', '-u', str(recipe / 'run_moonlight_16b_a3b_gsm8k_colocate.py'),
            '--mode', 'convert', '--num-nodes', '2', '--model-name', a.model_name],
          [models / f'{a.model_name}_torch_dist']),
        ('train', ['python3', '-u', str(recipe / 'launch_slurm.py'), '--job-id', a.job_id,
                   '--mode', 'train', '--log-dir', str(ray_logs), '--model-name', a.model_name,
                   *(['--num-rollout', str(a.num_rollout)] if a.num_rollout else ['--num-epochs', str(a.num_epochs)]),
                   '--output-dir', str(a.output_dir), '--run-id', a.run_id, *recipe_args],
                  [a.output_dir / 'tensorboard', a.output_dir / 'checkpoints', ray_logs]),
    ]
    for stage, command, paths in stages:
        if stage == 'train' and (a.output_dir / 'checkpoints/latest_checkpointed_iteration.txt').is_file():
            command.append('--resume')
        update(stage)
        watch = ['python3', '-u', str(recipe / 'watch_run.py'), '--log', str(logs / f'{stage}.log')]
        if stage == 'train' and a.time_limit_hours:
            watch += ['--time-limit-seconds', str(int(a.time_limit_hours * 3600))]
        for path in paths:
            watch += ['--watch-path', str(path)]
        guard = None
        guard_stream = None
        if stage == 'train':
            previous_status = logs / 'train.status.json'
            if previous_status.exists():
                previous_status.rename(logs / ('train.status.' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.json'))
            guard_stream = (logs / 'stall-guard.log').open('a')
            guard = subprocess.Popen(['python3', '-u', str(recipe / 'stall_guard.py'), str(a.output_dir)],
                                     stdout=guard_stream, stderr=subprocess.STDOUT)
        try:
            code = subprocess.call([*watch, '--', *command])
        finally:
            if guard is not None and guard.poll() is None:
                guard.terminate()
                guard.wait(timeout=15)
            if guard_stream is not None:
                guard_stream.close()
        if stage == 'train':
            subprocess.run(['srun', '--jobid', a.job_id, '--overlap', '--exact', '-N1', '-n1',
                            '-c1', '--gres=none', 'bash', str(wrapper), 'python',
                            str(recipe / 'export_metrics.py'), str(a.output_dir)], check=False)
        if code and stage == 'train' and str(json.loads((logs / 'train.status.json').read_text())
                                             .get('stop_reason')).startswith('TIME_LIMIT'):
            update('complete', stopped_at_time_limit_hours=a.time_limit_hours)
            return
        if code:
            update(f'{stage}_failed', returncode=code)
            raise SystemExit(code)
    update('complete')


if __name__ == '__main__':
    main()
