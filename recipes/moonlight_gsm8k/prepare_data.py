"""Prepare pinned GSM8K train/test JSONL plus manifest.json (row counts and sha256) in DATA_DIR.

Run in the Miles container (it has `datasets`), e.g. inside any allocation:
    bash container.sh python prepare_data.py            # pins the revision the 2026-11 runs used
The recipe refuses data whose checksums differ from the manifest. With --dataset-revision 740312a... (the default
below) the files are byte-identical to ours: train sha256 d6e8db52..., test 164b9f76....
"""

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path


def _label(answer: str) -> str:
    if '####' not in answer:
        raise ValueError('GSM8K answer is missing its final-answer delimiter')
    result = answer.rsplit('####', 1)[1].strip().replace(',', '')
    if not re.fullmatch(r'[+-]?\d+(?:\.\d+)?', result):
        raise ValueError(f'Unexpected GSM8K numeric answer: {result!r}')
    return str(Decimal(result).normalize()) if Decimal(result) == 0 else format(Decimal(result).normalize(), 'f')


def _row(row: dict, split: str, index: int) -> dict:
    # Only the question enters the prompt. The worked answer remains outside it.
    return {'id': f'gsm8k/{split}/{index}',
            'messages': [{'role': 'user', 'content': row['question'].strip() +
                          '\n\nSolve this problem step by step. Put the final numeric answer in \\boxed{}.'}],
            'label': _label(row['answer']),
            'metadata': {'source': 'openai/gsm8k', 'split': split}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(os.environ['DATA_DIR']) if os.environ.get('DATA_DIR') else None)
    parser.add_argument('--dataset-revision', default='740312add88f781978c0658806c59bc2815b9866')
    args = parser.parse_args()
    if args.data_dir is None:
        parser.error('set --data-dir or DATA_DIR')
    from datasets import load_dataset
    dataset = load_dataset('openai/gsm8k', 'main', revision=args.dataset_revision)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    if {row['question'].strip() for row in dataset['train']} & {row['question'].strip() for row in dataset['test']}:
        raise ValueError('Found identical questions in the train and test splits')
    manifest = {'dataset': 'openai/gsm8k', 'subset': 'main', 'revision': args.dataset_revision,
                'created_utc': datetime.now(timezone.utc).isoformat(), 'splits': {}}
    for split, count in [('train', 7473), ('test', 1319)]:
        if len(dataset[split]) != count:
            raise ValueError(f'Unexpected {split} row count: {len(dataset[split])}')
        path = args.data_dir / f'{split}.jsonl'
        temporary = path.with_suffix('.jsonl.partial')
        with temporary.open('w') as stream:
            for index, row in enumerate(dataset[split]):
                stream.write(json.dumps(_row(row, split, index), ensure_ascii=False) + '\n')
        temporary.replace(path)
        manifest['splits'][split] = {'rows': count, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    args.data_dir.joinpath('manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
