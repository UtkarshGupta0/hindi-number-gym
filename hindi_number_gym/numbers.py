"""Hindi (Devanagari) number words in the Indian numbering system.

Numbers 1-99 in Hindi are each a distinct, largely irregular word (e.g. 47 is
"सैंतालीस", 67 is "सड़सठ"), unlike English where 47 is built from "forty" + "seven".
Larger numbers use the Indian scale words सौ (100), हज़ार (1,000),
लाख (1,00,000) and करोड़ (1,00,00,000).

Spellings of 0-99 were checked against two independent references: the
`indic-numtowords` library and the romanized table on Wikipedia's
"Hindustani numerals" page. Where they disagreed, the canonical form below is the
spelling at least two of the three sources (the two references and the original
hand-written table) agreed on; the other attested spellings are kept in
``VARIANTS`` and can be sampled with ``variants=True``.
"""

from __future__ import annotations

import unicodedata
from random import Random
from typing import Optional


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


# Index i holds the canonical Hindi word for i (0-99).
_CANONICAL_0_99 = [
    "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छः", "सात", "आठ", "नौ",
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
    "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
    "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चवालीस", "पैंतालीस", "छियालीस", "सैंतालीस", "अड़तालीस", "उनचास",
    "पचास", "इक्यावन", "बावन", "तिरेपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
    "साठ", "इकसठ", "बासठ", "तिरेसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर",
    "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उन्यासी",
    "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी",
    "नब्बे", "इक्यानवे", "बानवे", "तिरानवे", "चौरानवे", "पचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे",
]

# Other attested spellings for numbers where sources disagree.
_VARIANTS_RAW: dict[int, list[str]] = {
    6: ["छह"],
    18: ["अट्ठारह"],
    44: ["चौंतालीस"],
    53: ["तिरपन"],
    63: ["तिरसठ"],
    66: ["छयासठ"],
    67: ["सरसठ"],
    79: ["उनासी"],
    88: ["अठासी"],
    95: ["पंचानवे"],
}

CANONICAL: list[str] = [_nfc(w) for w in _CANONICAL_0_99]
VARIANTS: dict[int, list[str]] = {k: [_nfc(w) for w in v] for k, v in _VARIANTS_RAW.items()}

# Indian scale words, largest first.
SCALES: list[tuple[int, str]] = [
    (10**7, _nfc("करोड़")),
    (10**5, _nfc("लाख")),
    (10**3, _nfc("हज़ार")),
    (10**2, _nfc("सौ")),
]

MAX_SUPPORTED = 10**9 - 1  # 99,99,99,999 (99 crore ...): every scale coefficient stays within 0-99

assert len(CANONICAL) == 100, "need exactly one canonical word for each of 0-99"
assert len(set(CANONICAL)) == 100, "canonical words must be unique"


def _word_0_99(k: int, rng: Optional[Random], variants: bool) -> str:
    if variants and rng is not None and k in VARIANTS:
        return rng.choice([CANONICAL[k], *VARIANTS[k]])
    return CANONICAL[k]


def to_hindi_words(n: int, rng: Optional[Random] = None, variants: bool = False) -> str:
    """Spell a non-negative integer (< 10**9) in Hindi words, Indian numbering system.

    >>> to_hindi_words(34567890)
    'तीन करोड़ पैंतालीस लाख सड़सठ हज़ार आठ सौ नब्बे'

    With ``variants=True`` and an ``rng``, numbers that have more than one attested
    spelling are rendered with a randomly chosen spelling.
    """
    if not isinstance(n, int) or isinstance(n, bool):
        raise TypeError(f"expected int, got {type(n).__name__}")
    if n < 0 or n > MAX_SUPPORTED:
        raise ValueError(f"n must be in [0, {MAX_SUPPORTED}], got {n}")
    if n == 0:
        return CANONICAL[0]

    parts: list[str] = []
    rem = n
    for value, word in SCALES:
        q, rem = divmod(rem, value)
        if q:
            parts.append(f"{_word_0_99(q, rng, variants)} {word}")
    if rem:
        parts.append(_word_0_99(rem, rng, variants))
    return " ".join(parts)


# Reverse lookup used by tests and for checking other spelling sources.
_WORD_TO_VALUE: dict[str, int] = {w: i for i, w in enumerate(CANONICAL)}
for _k, _vs in VARIANTS.items():
    for _w in _vs:
        _WORD_TO_VALUE[_w] = _k
_SCALE_TO_VALUE: dict[str, int] = {w: v for v, w in SCALES}


def from_hindi_words(text: str) -> int:
    """Parse Hindi number words (canonical or variant spellings) back to an int.

    Raises ValueError on any token it does not recognise.
    """
    tokens = _nfc(text).split()
    if not tokens:
        raise ValueError("empty input")
    if tokens == [CANONICAL[0]]:
        return 0

    total = 0
    pending: Optional[int] = None
    last_scale = MAX_SUPPORTED + 1
    for tok in tokens:
        if tok in _WORD_TO_VALUE:
            if pending is not None:
                raise ValueError(f"two number words in a row near {tok!r}")
            pending = _WORD_TO_VALUE[tok]
        elif tok in _SCALE_TO_VALUE:
            scale = _SCALE_TO_VALUE[tok]
            if pending is None:
                raise ValueError(f"scale word {tok!r} without a number before it")
            if scale >= last_scale:
                raise ValueError(f"scale words out of order at {tok!r}")
            if scale == 100 and pending > 9:
                raise ValueError("सौ must be preceded by a number 1-9")
            total += pending * scale
            last_scale = scale
            pending = None
        else:
            raise ValueError(f"unrecognised token {tok!r}")
    if pending is not None:
        total += pending
    return total
