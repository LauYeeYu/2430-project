"""Allocation-scoped Ray node, readiness, placement, and NCCL checks."""

import argparse
import json
import os
import shutil
import socket
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path

NUM_NODES = 2


def _ib_devices() -> str:
    ports = []
    for port in sorted(Path('/sys/class/infiniband').glob('*/ports/*')):
        if (port / 'state').read_text().strip().endswith('ACTIVE') and '400' in (port / 'rate').read_text():
            ports.append(f'{port.parents[1].name}:{port.name}')
    if not ports:
        raise RuntimeError('No active 400 Gb/s InfiniBand ports found')
    return '=' + ','.join(ports)


def _environment(args):
    values = {'NCCL_NVLS_ENABLE': '0', 'NCCL_IB_DISABLE': '0',
              'NCCL_IB_HCA': _ib_devices(), 'PYTHONUNBUFFERED': '1',
              'RAY_USAGE_STATS_ENABLED': '0', 'MASTER_ADDR': args.head_ip,
              'MILES_SCRIPT_EXTERNAL_RAY': '1',
              'RAY_ADDRESS': f'http://127.0.0.1:{args.dashboard_port}',
              'no_proxy': f'127.0.0.1,localhost,{args.head_ip}'}
    os.environ.update(values)
    return values


def _start(args):
    ip = socket.gethostbyname(socket.gethostname())
    command = ['ray', 'start', '--node-ip-address', ip, '--num-gpus', '4',
               '--num-cpus', '56', '--object-store-memory', str(8 * 1024**3),
               '--disable-usage-stats', '--block']
    if args.rank == 0:
        command += ['--head', '--port', str(args.port), '--dashboard-host', '127.0.0.1',
                    '--dashboard-port', str(args.dashboard_port), '--temp-dir', args.temp_dir]
    else:
        command += ['--address', f'{args.head_ip}:{args.port}']
        os.environ['RAY_TMPDIR'] = args.temp_dir
    print(json.dumps({'host': socket.gethostname(), 'command': command,
                      'NCCL_IB_HCA': os.environ['NCCL_IB_HCA']}), flush=True)
    os.execvp(command[0], command)


def _check(args):
    import ray
    from ray.util.placement_group import placement_group, remove_placement_group
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
    deadline = time.monotonic() + 180
    while True:
        try:
            ray.init(address=f'{args.head_ip}:{args.port}', logging_level='ERROR')
            if len([node for node in ray.nodes() if node['Alive']]) == NUM_NODES:
                break
            ray.shutdown()
        except Exception as error:
            print(f'Waiting for {NUM_NODES} Ray nodes: {error}', flush=True)
            ray.shutdown()
        if time.monotonic() > deadline:
            raise TimeoutError(f'{NUM_NODES}-node Ray cluster did not become ready')
        time.sleep(3)
    assert ray.cluster_resources().get('GPU') == 4 * NUM_NODES, ray.cluster_resources()

    @ray.remote(num_cpus=1, num_gpus=1)
    class Probe:
        def info(self):
            import torch
            return {'ip': ray.util.get_node_ip_address(), 'gpu': ray.get_gpu_ids()[0],
                    'cuda': torch.cuda.is_available(), 'name': torch.cuda.get_device_name(0)}

    pg = placement_group([{'CPU': 1, 'GPU': 1} for _ in range(4 * NUM_NODES)], strategy='PACK')
    actors = []
    try:
        ray.get(pg.ready(), timeout=90)
        actors = [Probe.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
            placement_group=pg, placement_group_bundle_index=index)).remote() for index in range(4 * NUM_NODES)]
        layout = ray.get([actor.info.remote() for actor in actors], timeout=120)
        assert sorted(Counter(item['ip'] for item in layout).values()) == [4] * NUM_NODES, layout
        assert all(item['cuda'] and 'H100' in item['name'] for item in layout), layout
        ordered = sorted(layout, key=lambda item: (socket.inet_aton(item['ip']), item['gpu']))
        assert all(len({item['ip'] for item in ordered[start:start + 4]}) == 1 for start in range(0, 4 * NUM_NODES, 4))
        print(json.dumps({'resources': ray.cluster_resources(), 'ordered_gpu_layout': ordered,
                          'tp2_cp2_groups_node_local': True, 'rollout_tp4_engines_node_local': True}, indent=2), flush=True)
    finally:
        for actor in actors:
            ray.kill(actor)
        remove_placement_group(pg)
        ray.shutdown()


def _nccl(args):
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(0)
    dist.init_process_group('nccl', init_method=f'tcp://{args.head_ip}:{args.port + 2}',
                            rank=args.rank, world_size=NUM_NODES, timeout=timedelta(seconds=120))
    try:
        value = torch.tensor([args.rank + 1.0], device='cuda')
        dist.all_reduce(value)
        torch.cuda.synchronize()
        expected = NUM_NODES * (NUM_NODES + 1) / 2
        assert value.item() == expected, value
        print(f'{socket.gethostname()}: {NUM_NODES}-node NCCL all_reduce passed ({expected}), HCA={os.environ["NCCL_IB_HCA"]}', flush=True)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=['start', 'ready', 'archive', 'check', 'nccl', 'train'], required=True)
    parser.add_argument('--head-ip', required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--dashboard-port', type=int, required=True)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--temp-dir', default='/tmp/miles-ray')
    parser.add_argument('--archive-dir', type=Path)
    args, train_args = parser.parse_known_args()
    _environment(args)
    if args.action == 'start':
        _start(args)
    elif args.action == 'archive':
        root = Path(args.temp_dir)
        for path in root.glob('**/session_*/logs/**/*'):
            if path.is_file() and path.suffix in {'.log', '.out', '.err', '.json', '.txt'}:
                try:
                    target = args.archive_dir / path.relative_to(root)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
                except OSError as error:
                    print(f'Archive skipped {path}: {error}', flush=True)
    elif args.action == 'ready':
        deadline = time.monotonic() + 120
        while True:
            try:
                with socket.create_connection((args.head_ip, args.port), timeout=2):
                    break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError('Ray GCS startup timed out from compute node')
                time.sleep(2)
    elif args.action == 'check':
        _check(args)
    elif args.action == 'nccl':
        _nccl(args)
    else:
        # Preserve the same dataclass CLI semantics as direct invocation.
        import sys

        from run_moonlight_16b_a3b_gsm8k_colocate import main as train_main
        sys.argv = [str(Path(__file__).with_name('run_moonlight_16b_a3b_gsm8k_colocate.py')), '--mode', 'train', *train_args]
        import typer
        typer.run(train_main)


if __name__ == '__main__':
    main()
