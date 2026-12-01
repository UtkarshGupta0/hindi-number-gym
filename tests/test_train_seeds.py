import importlib.util
import os
import sys

import pytest
import reasoning_gym

import hindi_number_gym  # noqa: F401  (registers the task)

_PATH = os.path.join(os.path.dirname(__file__), "..", "train", "grpo_train.py")
_spec = importlib.util.spec_from_file_location("grpo_train", _PATH)
grpo_train = importlib.util.module_from_spec(_spec)
sys.modules["grpo_train"] = grpo_train
_spec.loader.exec_module(grpo_train)


@pytest.mark.parametrize("seed", [7, 2026, 2000, 2026 + 9_999])
def test_overlapping_item_seeds_refused(seed):
    # Item i is seeded seed + i, so any overlap with the eval items' seeds repeats eval problems.
    with pytest.raises(SystemExit):
        grpo_train.check_seed_separation(seed, 4000)


def test_default_seed_gives_disjoint_problems():
    seed, n = grpo_train.DEFAULT_TRAIN_SEED, 4000
    grpo_train.check_seed_separation(seed, n)
    # The regression this guards: with seed 7, 33 of the 100 eval problems in these two cells
    # were exact copies of training problems. Only chance collisions are allowed now.
    key = lambda it: (tuple(it["metadata"]["terms"]), tuple(it["metadata"]["ops"]))  # noqa: E731
    cfg = dict(max_value=99_999, instruction_language="hi")
    train = {key(it) for it in reasoning_gym.create_dataset("hindi_number_arithmetic", seed=seed, size=n, min_terms=1, max_terms=3, **cfg)}
    shared = 0
    for terms in (1, 2):
        ev = reasoning_gym.create_dataset("hindi_number_arithmetic", seed=2026, size=50, min_terms=terms, max_terms=terms, **cfg)
        shared += sum(key(it) in train for it in ev)
    assert shared <= 2
