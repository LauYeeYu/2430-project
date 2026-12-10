"""Launch/check this recipe inside an existing two-node Slurm allocation.

Run on a cluster login node; default --mode plan does not start any processes.
--mode check starts a temporary Ray cluster, validates GPU placement and NCCL,
then stops its own steps. --mode train additionally submits the Miles recipe.
It does not submit, extend, or cancel the parent Slurm allocation.
"""

import argparse
import json
import os
import shlex
import signal
import socket
import subprocess
import uuid
from pathlib import Path

NUM_NODES = 2


def _step(job_id, node, cpus, gpu_request, wrapper, command):
    return ['srun', '--jobid', str(job_id), '--overlap', '--exact', '-N1', '-n1',
            '--cpus-per-task', str(cpus), '--nodelist', node, '--gres', gpu_request,
            'bash', str(wrapper), *command]


def _stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-id', default=os.environ.get('SLURM_JOB_ID'))
    parser.add_argument('--mode', choices=['plan', 'check', 'train'], default='plan')
    parser.add_argument('--log-dir', type=Path, default=None)
    parser.add_argument('--wrapper', type=Path, default=Path(__file__).resolve().with_name('container.sh'))
    args, train_args = parser.parse_known_args()
    if not args.job_id or not args.job_id.isdigit():
        parser.error('--job-id must be an existing numeric Slurm allocation ID')
    job = subprocess.check_output(['scontrol', 'show', 'job', '-o', args.job_id], text=True)
    fields = dict(token.split('=', 1) for token in job.split() if '=' in token)
    if fields.get('JobState') != 'RUNNING':
        raise RuntimeError('The Slurm allocation must be RUNNING')
    if not fields.get('UserId', '').endswith(f'({os.getuid()})'):
        raise RuntimeError('The allocation must belong to your current Unix user')
    nodes = subprocess.check_output(['scontrol', 'show', 'hostnames', fields['NodeList']], text=True).split()
    if len(nodes) != NUM_NODES or f'gres/gpu={4 * NUM_NODES}' not in fields.get('AllocTRES', ''):
        raise RuntimeError(f'Expected exactly {NUM_NODES} allocated nodes and {4 * NUM_NODES} GPUs')
    recipe = Path(__file__).resolve().parent
    instance = uuid.uuid4().hex[:8]  # infrastructure instance ID; Miles generates its own run ID
    log_dir = args.log_dir or recipe / 'logs' / f'{args.job_id}-{instance}'
    head_ip = socket.gethostbyname(nodes[0])
    # Stay above Ray's default worker-port range (10002-19999): a GCS port inside it makes `ray start` refuse.
    port = 20000 + int(instance, 16) % 7000
    common = ['--head-ip', head_ip, '--port', str(port), '--dashboard-port', str(port + 10000)]
    helper = ['python', str(recipe / 'cluster_node.py')]
    commands = [_step(args.job_id, node, 56, 'gpu:4', args.wrapper,
                     [*helper, '--action', 'start', '--rank', str(rank), *common,
                      '--temp-dir', f'/tmp/mr-{args.job_id}-{instance}'])
                for rank, node in enumerate(nodes)]
    check = _step(args.job_id, nodes[0], 2, 'none', args.wrapper, [*helper, '--action', 'check', *common])
    train = _step(args.job_id, nodes[0], 2, 'none', args.wrapper,
                  [*helper, '--action', 'train', *common, '--num-nodes', str(NUM_NODES), *train_args])
    if args.mode == 'plan':
        print(json.dumps({'nodes': nodes, 'start_commands': [shlex.join(cmd) for cmd in commands],
                          'check_command': shlex.join(check), 'train_command': shlex.join(train),
                          'log_dir': str(log_dir)}, indent=2))
        return
    log_dir.mkdir(parents=True, exist_ok=False)
    processes = []
    streams = []
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    previous = {sig: signal.signal(sig, interrupted) for sig in [signal.SIGINT, signal.SIGTERM, signal.SIGHUP]}
    try:
        for rank, command in enumerate(commands):
            stream = (log_dir / f'ray-node-{rank}.log').open('w')
            streams.append(stream)
            processes.append(subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT))
            if rank == 0:
                ready = _step(args.job_id, nodes[0], 1, 'none', args.wrapper,
                              [*helper, '--action', 'ready', *common])
                subprocess.run(ready, check=True, timeout=150)
        subprocess.run(check, check=True, timeout=360)
        nccl = [subprocess.Popen(_step(args.job_id, node, 2, 'gpu:1', args.wrapper,
                [*helper, '--action', 'nccl', '--rank', str(rank), *common])) for rank, node in enumerate(nodes)]
        processes.extend(nccl)
        for process in nccl:
            if process.wait(timeout=180):
                raise RuntimeError(f'{NUM_NODES}-node NCCL check failed')
        if args.mode == 'train':
            subprocess.run(train, check=True)
        print(f'{args.mode} completed; logs: {log_dir}', flush=True)
    finally:
        for rank, node in enumerate(nodes):
            archive = _step(args.job_id, node, 1, 'none', args.wrapper,
                            [*helper, '--action', 'archive', *common,
                             '--temp-dir', f'/tmp/mr-{args.job_id}-{instance}',
                             '--archive-dir', str(log_dir / f'internal-node-{rank}')])
            try:
                subprocess.run(archive, timeout=30, check=False)
            except Exception as error:
                print(f'Could not archive Ray internal logs on {node}: {error}', flush=True)
        for process in reversed(processes):
            _stop(process)
        for stream in streams:
            stream.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    main()
