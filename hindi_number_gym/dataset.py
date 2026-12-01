"""Reasoning Gym task: arithmetic on numbers written as Hindi words.

Each question gives one or more numbers spelled out in Hindi (Indian numbering
system: सौ, हज़ार, लाख, करोड़) and asks either for the number in digits or for the
result of adding and subtracting them. Answers are integers in digits and are
checked exactly, so the reward is fully verifiable.

Difficulty knobs:
  * ``max_value``  - how large the numbers get (99, then thousands, lakhs, crores)
  * ``num_terms``  - 1 term = convert words to digits; 2+ terms = arithmetic
  * ``instruction_language`` - question text in Hindi ("hi") or English ("en");
    the numbers themselves are always Hindi words unless ``number_format="digits"``
  * ``number_format="digits"`` - a control condition: the same arithmetic with the
    numbers written in digits, which isolates how much of the difficulty comes
    from reading Hindi number words rather than from the arithmetic itself
  * ``spelling_variants`` - sample other attested spellings (e.g. छह / छः for 6)
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from random import Random
from typing import Any, Optional

from reasoning_gym.coaching import BaseCurriculum, RangeAttributeDefinition, ScalarAttributeDefinition
from reasoning_gym.dataset import ProceduralDataset
from reasoning_gym.factory import DATASETS, register_dataset

from .numbers import MAX_SUPPORTED, to_hindi_words

DATASET_NAME = "hindi_number_arithmetic"
MAX_TERMS = 6

_TEMPLATES = {
    "hi": {
        "convert": "नीचे शब्दों में लिखी संख्या को अंकों में लिखिए:\n{n0}",
        "add": "{n0} और {n1} का योग कितना है?",
        "sub": "{n0} में से {n1} घटाने पर कितना बचता है?",
        "chain_start": "{n0} से शुरू कीजिए।",
        "chain_add": " फिर उसमें {x} जोड़िए।",
        "chain_sub": " फिर उसमें से {x} घटाइए।",
        "chain_end": " अंतिम परिणाम क्या है?",
        "suffix": "\n\nउत्तर केवल अंकों (0-9) में दीजिए।",
    },
    "en": {
        "convert": "Write the following Hindi number in digits:\n{n0}",
        "add": "What is the sum of {n0} and {n1}?",
        "sub": "What is {n0} minus {n1}?",
        "chain_start": "Start with {n0}.",
        "chain_add": " Then add {x}.",
        "chain_sub": " Then subtract {x}.",
        "chain_end": " What is the final result?",
        "suffix": "\n\nGive your answer in digits (0-9) only.",
    },
}

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_SEPARATORS = re.compile(r"[,\s ​ _]")


def parse_integer_answer(answer: Optional[str]) -> Optional[int]:
    """Read an integer from a model's (already extracted) answer string.

    Accepts Devanagari digits, thousands separators in either the Indian
    (1,23,456) or international (123,456) style, surrounding whitespace, and a
    trailing full stop or Hindi danda (।). Anything else returns None.
    """
    if not isinstance(answer, str):
        return None
    s = unicodedata.normalize("NFC", answer).translate(_DEVANAGARI_DIGITS).strip()
    s = s.rstrip("।.").strip()
    s = _SEPARATORS.sub("", s)
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    return None


@dataclass
class HindiNumberArithmeticConfig:
    min_value: int = 1
    max_value: int = 99
    min_terms: int = 1
    max_terms: int = 1
    allow_subtraction: bool = True
    instruction_language: str = "hi"  # "hi" or "en"
    number_format: str = "words"  # "words" or "digits" (control condition)
    spelling_variants: bool = False

    size: int = 500
    seed: Optional[int] = None

    def validate(self) -> None:
        assert 0 <= self.min_value <= self.max_value, "need 0 <= min_value <= max_value"
        assert self.max_value <= MAX_SUPPORTED, f"max_value must be <= {MAX_SUPPORTED}"
        assert 1 <= self.min_terms <= self.max_terms <= MAX_TERMS, f"need 1 <= min_terms <= max_terms <= {MAX_TERMS}"
        assert self.instruction_language in _TEMPLATES, "instruction_language must be 'hi' or 'en'"
        assert self.number_format in ("words", "digits"), "number_format must be 'words' or 'digits'"
        assert not (
            self.number_format == "digits" and self.min_terms < 2
        ), "number_format='digits' needs min_terms >= 2 (converting digits to digits is not a task)"
        assert self.size > 0, "size must be positive"


class HindiNumberArithmeticDataset(ProceduralDataset):
    """Convert Hindi number words to digits, or add/subtract numbers written as Hindi words."""

    def __init__(self, config: HindiNumberArithmeticConfig):
        super().__init__(config=config, seed=config.seed, size=config.size)

    def _render(self, n: int, rng: Random) -> str:
        if self.config.number_format == "digits":
            return str(n)
        return to_hindi_words(n, rng=rng, variants=self.config.spelling_variants)

    def _sample_problem(self, rng: Random) -> tuple[str, list[int], list[str], int]:
        """Choose the numbers and operations. Uses only ``rng`` and only config
        fields that affect the maths, so the same seed gives the same problem in
        every presentation (Hindi/English instructions, words/digits, variants)."""
        cfg = self.config
        num_terms = rng.randint(cfg.min_terms, cfg.max_terms)
        terms = [rng.randint(cfg.min_value, cfg.max_value) for _ in range(num_terms)]

        if num_terms == 1:
            return "convert", terms, [], terms[0]
        if num_terms == 2:
            if cfg.allow_subtraction and rng.random() < 0.5:
                terms.sort(reverse=True)  # keep the result non-negative
                return "sub", terms, ["-"], terms[0] - terms[1]
            return "add", terms, ["+"], terms[0] + terms[1]

        ops: list[str] = []
        running = terms[0]
        for x in terms[1:]:
            op = "-" if (cfg.allow_subtraction and rng.random() < 0.5) else "+"
            if op == "-" and x > running:
                op = "+"  # never subtract more than we have
            running = running - x if op == "-" else running + x
            ops.append(op)
        return "chain", terms, ops, running

    def __getitem__(self, idx: int) -> dict[str, Any]:
        cfg = self.config
        rng = Random(self.seed + idx)
        task_type, terms, ops, solution = self._sample_problem(rng)

        # Separate stream for presentation choices (spelling variants), drawn after
        # the problem is fixed so it can never change the numbers or operations.
        render_rng = Random(rng.getrandbits(64))
        t = _TEMPLATES[cfg.instruction_language]
        words = [self._render(x, render_rng) for x in terms]

        if task_type == "convert":
            body = t["convert"].format(n0=words[0])
        elif task_type in ("add", "sub"):
            body = t[task_type].format(n0=words[0], n1=words[1])
        else:
            body = t["chain_start"].format(n0=words[0])
            for w, op in zip(words[1:], ops):
                body += t["chain_sub" if op == "-" else "chain_add"].format(x=w)
            body += t["chain_end"]

        question = body + t["suffix"]
        return {
            "question": question,
            "answer": str(solution),
            "metadata": {
                "source_dataset": DATASET_NAME,
                "source_index": idx,
                "task_type": task_type,
                "terms": terms,
                "ops": ops,
                "solution": solution,
                "instruction_language": cfg.instruction_language,
                "number_format": cfg.number_format,
                "spelling_variants": cfg.spelling_variants,
                "difficulty": {
                    "max_value": cfg.max_value,
                    "num_terms": (cfg.min_terms, cfg.max_terms),
                },
            },
        }

    def score_answer(self, answer: Optional[str], entry: dict[str, Any]) -> float:
        """1.0 if the answer is exactly the right integer, otherwise 0.0."""
        value = parse_integer_answer(answer)
        return 1.0 if value is not None and value == entry["metadata"]["solution"] else 0.0


class HindiNumberArithmeticCurriculum(BaseCurriculum):
    def __init__(self):
        super().__init__(HindiNumberArithmeticCurriculum.__name__, HindiNumberArithmeticConfig)
        self._define_attributes(
            ScalarAttributeDefinition(
                name="max_value",
                field_name="max_value",
                levels=[99, 999, 99_999, 99_99_999, 99_99_99_999],
                description="Largest number used (up to 99, hundreds, thousands, lakhs, crores)",
            ),
            RangeAttributeDefinition(
                name="num_terms",
                levels=[1, 2, 3, 4],
                description="Number of terms (1 = convert words to digits)",
                lower_field_name="min_terms",
                upper_field_name="max_terms",
            ),
        )


if DATASET_NAME not in DATASETS:  # safe to import twice (e.g. re-running a notebook cell)
    register_dataset(
        DATASET_NAME,
        HindiNumberArithmeticDataset,
        HindiNumberArithmeticConfig,
        HindiNumberArithmeticCurriculum,
    )
