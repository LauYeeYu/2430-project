"""Rollout data source that deletes the previous checkpoint right before each new one is written.

Only one checkpoint (~210 GB for Moonlight-16B-A3B) is kept at a time, and the watcher's prune-after-save
(watch_run.py) is not enough. Miles saves the rollout side first (RolloutExecutor.save -> data_source.save) and then
the Megatron model, so this hook runs before any model shard is written. It removes the tracker first, then every
complete iter_<n>/ and rollout/<n>/ under the save directory; until the new save finishes there is no checkpoint.
Selected with --data-source-path presave_prune.PruneBeforeSaveDataSource (the recipe directory is on PYTHONPATH).
"""
import logging
import re
import shutil
from pathlib import Path

from miles.rollout.data_source import RolloutDataSource

logger = logging.getLogger(__name__)


def prune_checkpoints(root: Path) -> list[str]:
    """Delete the tracker and all complete model/rollout checkpoints under root; return the removed names."""
    old = [p for p in root.iterdir() if p.is_dir() and re.fullmatch(r'iter_[0-9]+', p.name)]
    rollout = root / 'rollout'
    if rollout.is_dir():
        old += [p for p in rollout.iterdir() if p.is_dir() and p.name.isdigit()]
    if not old:
        return []
    (root / 'latest_checkpointed_iteration.txt').unlink(missing_ok=True)
    for path in old:
        shutil.rmtree(path)
    return [str(p.relative_to(root)) for p in old]


class PruneBeforeSaveDataSource(RolloutDataSource):
    def save(self, directory: Path) -> None:
        # directory = <save>/rollout/.tmp-<rollout_id>-<pid>/data_source (simple_checkpointer.atomic_save_folder)
        root = Path(directory).parents[2]
        removed = prune_checkpoints(root)
        if removed:
            logger.info(f'PRESAVE_PRUNE removed {removed} under {root} before saving the new checkpoint')
        super().save(directory)
