"""Semantic progress guard for an active training attempt, on its supervisor node."""
import argparse
import json
import os
import re
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('run_dir', type=Path)
a = p.parse_args()
logs = a.run_dir / 'logs'
trace = logs / 'train.log'
state = logs / 'train.status.json'
position = trace.stat().st_size if trace.exists() else 0
last = time.monotonic()
files_before = None
ansi = re.compile(r'\x1b\[[0-9;]*m')
seen = set()

def save(**values):
    target = logs / 'stall-guard.status.json'
    temporary = target.with_name(f'{target.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps({'guard_version': 2,
        'updated_utc': datetime.now(timezone.utc).isoformat(), **values}, indent=2))
    temporary.replace(target)

while True:
    try:
        status = json.loads(state.read_text())
    except (OSError, ValueError):
        status = {}
    if status.get('returncode') is not None:
        save(stage='process_exited', returncode=status['returncode'])
        break
    if trace.exists():
        with trace.open(errors='replace') as stream:
            stream.seek(position)
            text = stream.read()
            position = stream.tell()
        for raw in text.splitlines():
            line = ansi.sub('', raw).strip()
            if not line or re.search(r'Waiting for|waiting for|Gated launch waiting|heartbeat', line):
                continue
            if re.search(r'/(?:health(?:_generate)?|model_info|get_server_info)\b', line):
                continue
            if re.match(r'^\d{4}-\d\d-\d\dT.* (OUTPUT|FILE_PROGRESS)', line):
                continue
            line = re.sub(r'\[20\d\d-[^]]+\]', '', line)
            line = re.sub(r'^\([^)]*(?:pid=)[^)]*\)', '', line).strip()
            if line and line not in seen:
                if len(seen) > 100000:
                    seen.clear()
                seen.add(line)
                last = time.monotonic()
    files = []
    for folder in (a.run_dir / 'tensorboard', a.run_dir / 'checkpoints'):
        for f in folder.rglob('*') if folder.exists() else []:
            if folder.name == 'checkpoints':
                relative = f.relative_to(folder)
                if not (relative.parts[0].startswith('iter_') or
                        relative.name == 'latest_checkpointed_iteration.txt'):
                    continue  # Audit/health events are not checkpoint-writing progress.
            try:
                if f.is_file():
                    st = f.stat()
                    files.append((str(f), st.st_size, st.st_mtime_ns))
            except OSError:
                pass
    current = sorted(files)
    if current != files_before:
        files_before = current
        last = time.monotonic()
    idle = time.monotonic() - last
    save(stage='monitoring', idle_seconds=round(idle), launcher_pid=status.get('pid'))
    if idle > 300 and status.get('pid'):
        reason = f'STALL: no meaningful training or artifact progress for {idle:.0f}s'
        print(reason, flush=True)
        save(stage='stall_killed', reason=reason, launcher_pid=status['pid'])
        os.killpg(status['pid'], signal.SIGTERM)
        break
    time.sleep(10)
