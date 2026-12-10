"""Shared readers for the comparison scripts: <run>/metrics.csv (export_metrics.py) and expert_reloc.jsonl."""
import csv
import json
from pathlib import Path


def load_metrics(run: Path) -> dict[str, dict[int, float]]:
    """tag -> {step: value}."""
    out: dict[str, dict[int, float]] = {}
    with (run / 'metrics.csv').open() as f:
        for row in csv.DictReader(f):
            out.setdefault(row['tag'], {})[int(row['step'])] = float(row['value'])
    return out


def relocation_events(run: Path) -> list[dict]:
    log = run / 'expert_reloc/expert_reloc.jsonl'
    if not log.is_file():
        return []
    return [e for e in map(json.loads, log.read_text().splitlines()) if e.get('event') == 'relocate']


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float('nan')
