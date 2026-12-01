import pytest
import reasoning_gym
from reasoning_gym.factory import get_score_answer_fn

import hindi_number_gym  # noqa: F401  (registers the task)
from hindi_number_gym import (
    DATASET_NAME,
    HindiNumberArithmeticConfig,
    HindiNumberArithmeticCurriculum,
    HindiNumberArithmeticDataset,
    from_hindi_words,
    parse_integer_answer,
)


def make(**kw):
    kw.setdefault("seed", 123)
    kw.setdefault("size", 200)
    return reasoning_gym.create_dataset(DATASET_NAME, **kw)


def recompute(meta):
    terms, ops = meta["terms"], meta["ops"]
    total = terms[0]
    for x, op in zip(terms[1:], ops):
        total = total + x if op == "+" else total - x
    return total


CONFIGS = [
    dict(),
    dict(max_value=99_99_99_999),
    dict(max_value=999, min_terms=2, max_terms=2),
    dict(max_value=99_999, min_terms=3, max_terms=4),
    dict(max_value=99_99_999, min_terms=2, max_terms=4, instruction_language="en"),
    dict(max_value=999, min_terms=2, max_terms=3, number_format="digits"),
    dict(max_value=99, spelling_variants=True),
    dict(min_value=0, max_value=5, min_terms=2, max_terms=6),
]


@pytest.mark.parametrize("cfg", CONFIGS)
def test_items_are_well_formed_and_correct(cfg):
    ds = make(**cfg)
    for item in ds:
        meta = item["metadata"]
        assert set(item) == {"question", "answer", "metadata"}
        assert meta["source_dataset"] == DATASET_NAME
        assert item["answer"] == str(meta["solution"])
        assert recompute(meta) == meta["solution"]
        assert meta["solution"] >= 0
        lo, hi = ds.config.min_value, ds.config.max_value
        assert all(lo <= t <= hi for t in meta["terms"])
        assert ds.config.min_terms <= len(meta["terms"]) <= ds.config.max_terms
        assert ds.score_answer(item["answer"], item) == 1.0


def test_running_total_never_negative_in_chains():
    ds = make(max_value=999, min_terms=3, max_terms=6, size=500)
    for item in ds:
        running = item["metadata"]["terms"][0]
        for x, op in zip(item["metadata"]["terms"][1:], item["metadata"]["ops"]):
            running = running + x if op == "+" else running - x
            assert running >= 0


def test_numbers_appear_in_question_as_hindi_words():
    ds = make(max_value=99_99_999, min_terms=1, max_terms=1)
    for item in ds:
        n = item["metadata"]["terms"][0]
        line = item["question"].split("\n")[1]  # convert template puts the number on line 2
        assert from_hindi_words(line) == n
        assert not any(ch.isdigit() and ch.isascii() for ch in line)


def test_deterministic_given_seed():
    a, b = make(seed=5), make(seed=5)
    assert [x["question"] for x in a] == [x["question"] for x in b]
    c = make(seed=6)
    assert [x["question"] for x in a] != [x["question"] for x in c]


def test_same_problem_across_presentations():
    # The digits control and the English-instruction ablation must be paired with the
    # Hindi-words condition: same seed -> same numbers and operations.
    base = dict(seed=9, size=300, max_value=99_999, min_terms=2, max_terms=4)
    variants = [
        dict(),
        dict(number_format="digits"),
        dict(instruction_language="en"),
        dict(spelling_variants=True),
        dict(number_format="digits", instruction_language="en"),
    ]
    sets = [[(x["metadata"]["terms"], x["metadata"]["ops"]) for x in make(**base, **v)] for v in variants]
    for s in sets[1:]:
        assert s == sets[0]


@pytest.mark.parametrize(
    "answer, ok",
    [
        ("1234", True),
        (" 1234 ", True),
        ("1,234", True),
        ("1,23,4", True),
        ("१२३४", True),
        ("1234।", True),
        ("1234.", True),
        ("+1234", True),
        ("1 234", True),
        ("1235", False),
        ("1234.5", False),
        ("about 1234", False),
        ("एक हज़ार दो सौ चौंतीस", False),
        ("", False),
        (None, False),
    ],
)
def test_score_answer_formats(answer, ok):
    ds = make()
    entry = {"metadata": {"solution": 1234}}
    assert ds.score_answer(answer, entry) == (1.0 if ok else 0.0)


def test_parse_integer_answer():
    assert parse_integer_answer("३,४५,६७,८९०") == 34567890
    assert parse_integer_answer("-12") == -12
    assert parse_integer_answer("12a") is None


def test_factory_score_fn():
    item = make()[0]
    fn = get_score_answer_fn(DATASET_NAME)
    assert fn(item["answer"], item) == 1.0
    assert fn(str(item["metadata"]["solution"] + 1), item) == 0.0


@pytest.mark.parametrize(
    "bad",
    [
        dict(min_value=10, max_value=5),
        dict(max_value=10**9),
        dict(min_terms=0),
        dict(min_terms=3, max_terms=2),
        dict(max_terms=7),
        dict(instruction_language="fr"),
        dict(number_format="roman"),
        dict(number_format="digits", min_terms=1, max_terms=2),
    ],
)
def test_config_validation(bad):
    with pytest.raises(AssertionError):
        HindiNumberArithmeticConfig(**bad).validate()


def test_curriculum_levels_all_valid():
    cur = HindiNumberArithmeticCurriculum()
    for v_level in range(5):
        for t_level in range(4):
            cur.set_attr_level("max_value", v_level)
            cur.set_attr_level("num_terms", t_level)
            cfg = cur.generate_configuration({"seed": 1, "size": 20})
            cfg.validate()
            ds = HindiNumberArithmeticDataset(cfg)
            for item in ds:
                assert ds.score_answer(item["answer"], item) == 1.0
    cur.set_attr_level("max_value", 4)
    cur.set_attr_level("num_terms", 3)
    cfg = cur.generate_configuration({"seed": 1})
    assert cfg.max_value == 99_99_99_999 and (cfg.min_terms, cfg.max_terms) == (1, 4)
