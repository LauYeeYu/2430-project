"""Persist timestamped stdout and stop the owned process group after 5 idle minutes."""
import argparse
import json
import os
import re
import selectors
import shutil
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--log', required=True, type=Path)
    p.add_argument('--watch-path', action='append', default=[], type=Path)
    p.add_argument('--idle-seconds', type=int, default=300)
    p.add_argument('--time-limit-seconds', type=int, default=0, help='Stop the command after this long; 0 = no limit')
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    cmd = a.command[1:] if a.command[:1] == ['--'] else a.command
    a.log.parent.mkdir(parents=True, exist_ok=True)
    status = a.log.with_suffix('.status.json')
    with a.log.open('ab', buffering=0) as log:
        def record(message):
            log.write((datetime.now(timezone.utc).isoformat() + ' ' + message + '\n').encode())
        record('START ' + json.dumps(cmd))
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith(('SLURM_', 'SRUN_'))}
        proc = subprocess.Popen(cmd, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                start_new_session=True, bufsize=0)
        sel = selectors.DefaultSelector()
        sel.register(proc.stdout, selectors.EVENT_READ)
        started = last = time.monotonic()
        scan = 0
        signature = None
        stopped = None
        def terminate(reason):
            nonlocal stopped
            stopped = reason
            record(reason)
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
        def interrupted(signum, frame):
            terminate(f'SIGNAL {signum}')
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, interrupted)
        while sel.get_map():
            for key, event in sel.select(timeout=1):
                chunk = os.read(key.fd, 65536)
                if chunk:
                    record('OUTPUT')
                    log.write(chunk)
                    last = time.monotonic()
                else:
                    sel.unregister(key.fileobj)
            now = time.monotonic()
            if now - scan >= 15:
                for root in a.watch_path:
                    if root.name != 'checkpoints':
                        continue
                    # The recipe writes the policy next to checkpoints/; without it keep the newest one.
                    try:
                        policy = json.loads((root.parent / 'retention.json').read_text())
                    except (OSError, ValueError):
                        policy = {}
                    keep = max(1, int(policy.get('keep_checkpoints', 1)))
                    try:
                        latest = int((root / 'latest_checkpointed_iteration.txt').read_text().strip())
                        completed = sorted((int(f.name[5:]), f) for f in root.iterdir()
                                           if f.is_dir() and re.fullmatch(r'iter_[0-9]+', f.name)
                                           and int(f.name[5:]) <= latest)
                        for iteration, folder in completed[:-keep]:
                            shutil.rmtree(folder)
                            record(f'CHECKPOINT_RETENTION removed={folder.name}; keep_latest={keep}')
                    except (OSError, ValueError):
                        pass
                stats = []
                for root in a.watch_path:
                    for f in root.rglob('*') if root.exists() else []:
                        try:
                            if f.is_file():
                                st = f.stat()
                                stats.append((str(f), st.st_size, st.st_mtime_ns))
                        except OSError:
                            pass
                current = sorted(stats)
                if current != signature:
                    signature = current
                    last = now
                    record(f'FILE_PROGRESS files={len(stats)} bytes={sum(x[1] for x in stats)}')
                scan = now
            status.write_text(json.dumps({'pid': proc.pid, 'command': cmd,
                'idle_seconds': round(now-last), 'returncode': proc.poll(),
                'stop_reason': stopped, 'updated_utc': datetime.now(timezone.utc).isoformat()}, indent=2))
            if proc.poll() is None and a.time_limit_seconds and now - started > a.time_limit_seconds:
                terminate(f'TIME_LIMIT: reached {a.time_limit_seconds}s')
            elif proc.poll() is None and now - last > a.idle_seconds:
                terminate(f'STALL: no output or watched-file progress for {a.idle_seconds}s')
        code = proc.wait()
        record(f'EXIT {code}; stop_reason={stopped}')
        status.write_text(json.dumps({'returncode': code, 'stop_reason': stopped,
            'updated_utc': datetime.now(timezone.utc).isoformat()}, indent=2))
        raise SystemExit(code if code else (124 if stopped else 0))


if __name__ == '__main__':
    main()
