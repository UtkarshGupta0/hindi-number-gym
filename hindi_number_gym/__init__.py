"""Hindi number-word reasoning tasks for Reasoning Gym.

Importing this package registers the ``hindi_number_arithmetic`` dataset, so it can
be created through Reasoning Gym's normal factory:

    import hindi_number_gym  # noqa: F401  (registers the task)
    import reasoning_gym
    data = reasoning_gym.create_dataset("hindi_number_arithmetic", size=10, seed=42)
"""

from .dataset import (
    DATASET_NAME,
    HindiNumberArithmeticConfig,
    HindiNumberArithmeticCurriculum,
    HindiNumberArithmeticDataset,
    parse_integer_answer,
)
from .numbers import CANONICAL, MAX_SUPPORTED, VARIANTS, from_hindi_words, to_hindi_words

__all__ = [
    "DATASET_NAME",
    "HindiNumberArithmeticConfig",
    "HindiNumberArithmeticCurriculum",
    "HindiNumberArithmeticDataset",
    "parse_integer_answer",
    "CANONICAL",
    "VARIANTS",
    "MAX_SUPPORTED",
    "from_hindi_words",
    "to_hindi_words",
]

__version__ = "0.1.0"
