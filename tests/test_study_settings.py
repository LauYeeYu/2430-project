import numpy as np
import pytest

from rollout_sched import study_settings
from rollout_sched.lengths import LengthStudy
from rollout_sched.study_settings import STOCK_CLIP, clip_for, epoch_means


@pytest.fixture
def study():
    """Two epochs of two steps, four samples per step, with a long tail so mean != median."""
    length = np.array([10, 20, 30, 1000,  # epoch 1
                       40, 50, 60, 2000,
                       5, 6, 7, 8,  # epoch 2
                       1, 2, 3, 4])
    n = len(length)
    return LengthStudy(prompt_ids=np.arange(2), step=np.repeat(np.arange(4), 4),
                       epoch=np.repeat([1, 2], 8), prompt=np.tile([0, 0, 1, 1], 4),
                       sample=np.tile([0, 1], n // 2), length=length,
                       truncated=np.zeros(n, dtype=bool), max_len=4096)


@pytest.mark.parametrize("spec, f", [("emean", np.mean), ("emed", np.median)])
def test_epoch_clip(study, spec, f):
    """Before any step finishes: stock. Epoch 1: the statistic of the finished steps. Later:
    of the whole previous epoch, never of the current epoch's finished steps."""
    means = epoch_means(study)
    assert clip_for(spec, study, 0, 1, means) == STOCK_CLIP
    assert clip_for(spec, study, 1, 1, means) == round(f([10, 20, 30, 1000]))
    epoch1 = study.length[:8]
    for step in (2, 3):
        assert clip_for(spec, study, step, 2, means) == round(f(epoch1))


def test_emed_is_the_median(study):
    means = epoch_means(study)
    assert clip_for("emed", study, 1, 1, means) == 25  # not the mean, 265
    assert clip_for("emed", study, 3, 2, means) == 45  # (40 + 50) / 2, not the mean, 401
    assert clip_for("emean", study, 1, 1, means) == 265
    assert clip_for("emean", study, 3, 2, means) == 401


def test_stock_follows_the_setup(study, monkeypatch):
    """A setup with a longer limit patches STOCK_CLIP; both clips fall back to it."""
    monkeypatch.setattr(study_settings, "STOCK_CLIP", 16_384)
    for spec in ("emean", "emed"):
        assert clip_for(spec, study, 0, 1, epoch_means(study)) == 16_384
