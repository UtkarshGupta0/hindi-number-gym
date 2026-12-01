import random
import unicodedata

import pytest

from hindi_number_gym.numbers import (
    CANONICAL,
    MAX_SUPPORTED,
    VARIANTS,
    from_hindi_words,
    to_hindi_words,
)


def nfc(s):
    return unicodedata.normalize("NFC", s)


def test_table_shape():
    assert len(CANONICAL) == 100
    assert len(set(CANONICAL)) == 100
    variant_words = [w for vs in VARIANTS.values() for w in vs]
    assert not set(variant_words) & set(CANONICAL), "a variant must not collide with another number's word"
    assert len(variant_words) == len(set(variant_words))


@pytest.mark.parametrize(
    "n, expected",
    [
        (0, "शून्य"),
        (7, "सात"),
        (47, "सैंतालीस"),
        (100, "एक सौ"),
        (105, "एक सौ पाँच"),
        (1000, "एक हज़ार"),
        (1234, "एक हज़ार दो सौ चौंतीस"),
        (100000, "एक लाख"),
        (1000000, "दस लाख"),
        (10**7, "एक करोड़"),
        (34567890, "तीन करोड़ पैंतालीस लाख सड़सठ हज़ार आठ सौ नब्बे"),
        (MAX_SUPPORTED, "निन्यानवे करोड़ निन्यानवे लाख निन्यानवे हज़ार नौ सौ निन्यानवे"),
    ],
)
def test_known_values(n, expected):
    assert to_hindi_words(n) == nfc(expected)


def test_round_trip_exhaustive_small():
    for n in range(0, 20_000):
        assert from_hindi_words(to_hindi_words(n)) == n


def test_round_trip_random_large():
    rng = random.Random(0)
    for _ in range(5_000):
        n = rng.randint(0, MAX_SUPPORTED)
        assert from_hindi_words(to_hindi_words(n)) == n


def test_variants_round_trip_and_actually_vary():
    rng = random.Random(1)
    seen = {k: set() for k in VARIANTS}
    for _ in range(2_000):
        k = rng.choice(list(VARIANTS))
        w = to_hindi_words(k, rng=rng, variants=True)
        seen[k].add(w)
        assert from_hindi_words(w) == k
    for k, words in seen.items():
        assert len(words) == 1 + len(VARIANTS[k]), f"not every spelling of {k} was sampled"


def test_rejects_out_of_range_and_bad_types():
    with pytest.raises(ValueError):
        to_hindi_words(-1)
    with pytest.raises(ValueError):
        to_hindi_words(MAX_SUPPORTED + 1)
    with pytest.raises(TypeError):
        to_hindi_words(3.0)
    with pytest.raises(TypeError):
        to_hindi_words(True)


def test_parser_rejects_garbage():
    for bad in ["", "बीस बीस", "सौ", "बारह सौ", "हज़ार एक लाख", "abc"]:
        with pytest.raises(ValueError):
            from_hindi_words(bad)


# --- Cross-check against an independent implementation --------------------------
# indic-numtowords is a separate library; it agrees with our canonical table on 95
# of 0-99. For the other 5 it uses a different but attested spelling, which must be
# in our VARIANTS list (and our canonical form for those 5 is the one Wikipedia's
# "Hindustani numerals" table gives).

numtowords = pytest.importorskip("indic_numtowords")


def ref(n):
    return nfc(numtowords.num2words(n, lang="hi"))


def test_reference_agrees_on_0_99_up_to_documented_variants():
    for n in range(100):
        theirs = ref(n)
        if theirs != CANONICAL[n]:
            assert n in VARIANTS and theirs in VARIANTS[n], f"{n}: reference says {theirs!r}, we say {CANONICAL[n]!r}"


def test_reference_disagreements_are_exactly_the_documented_ones():
    disagree = {n for n in range(100) if ref(n) != CANONICAL[n]}
    assert disagree == {18, 44, 66, 67, 88}


def test_reference_compound_numbers_parse_to_same_value():
    # Parsing the reference library's spelling with our parser must give back n.
    # This checks the compound structure (सौ/हज़ार/लाख/करोड़) independently.
    rng = random.Random(2)
    samples = [0, 1, 100, 101, 999, 1000, 100000, 10**7, MAX_SUPPORTED]
    samples += [rng.randint(0, MAX_SUPPORTED) for _ in range(3_000)]
    for n in samples:
        assert from_hindi_words(ref(n)) == n, n
