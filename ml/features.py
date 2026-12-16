"""Deterministic Python feature extractor matching docs/08-contracts.md Sections 2.1-2.5 and 5.3.

Owner: Member 2
Inputs: password string, shared/lexicon.json (70% split) | Outputs: list of 24 float32-cast Python floats
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any
import numpy as np

MAX_LEN: int = 128

LEET_MAP: dict[str, str] = {
    "@": "a",
    "4": "a",
    "0": "o",
    "1": "i",
    "3": "e",
    "$": "s",
    "5": "s",
    "7": "t",
}

KEYBOARD_ROWS: tuple[str, ...] = (
    "1234567890",
    "qwertyuiop",
    "asdfghjkl",
    "zxcvbnm",
)

_KEYBOARD_POS: dict[str, tuple[int, int]] = {
    ch: (row_idx, col_idx)
    for row_idx, row in enumerate(KEYBOARD_ROWS)
    for col_idx, ch in enumerate(row)
}

FEATURE_NAMES: list[str] = [
    "length",
    "naive_entropy_bits",
    "n_lower",
    "n_upper",
    "n_digit",
    "n_symbol",
    "n_classes",
    "shannon_entropy",
    "max_repeat_run",
    "unique_char_ratio",
    "longest_sequence_run",
    "longest_keyboard_walk",
    "ends_with_year",
    "has_year_anywhere",
    "trailing_digit_len",
    "leet_count",
    "word_plus_suffix",
    "capitalised_first_only",
    "has_indic_token",
    "indic_coverage",
    "longest_indic_token_len",
    "has_common_token",
    "common_coverage",
    "longest_common_token_len",
]

FEATURE_GROUPS: dict[str, list[int]] = {
    "Length": [0, 1],
    "CharClasses": [2, 3, 4, 5, 6],
    "Entropy": [7],
    "RepeatsSequences": [8, 9, 10],
    "KeyboardWalk": [11],
    "YearsSuffix": [12, 13, 14],
    "Leetspeak": [15],
    "Structure": [16, 17],
    "IndicLexicon": [18, 19, 20],
    "CommonTokens": [21, 22, 23],
}

_DEFAULT_LEXICON_PATH: Path = Path(__file__).resolve().parent.parent / "shared" / "lexicon.json"
_CACHED_LEXICON: dict[str, Any] | None = None


def _is_ascii_lower(ch: str) -> bool:
    code = ord(ch)
    return 0x61 <= code <= 0x7A


def _is_ascii_upper(ch: str) -> bool:
    code = ord(ch)
    return 0x41 <= code <= 0x5A


def _is_ascii_digit(ch: str) -> bool:
    code = ord(ch)
    return 0x30 <= code <= 0x39


def _is_ascii_letter(ch: str) -> bool:
    return _is_ascii_lower(ch) or _is_ascii_upper(ch)


def _to_ascii_lower(text: str) -> str:
    chars: list[str] = []
    for ch in text:
        if _is_ascii_upper(ch):
            chars.append(chr(ord(ch) + 32))
        else:
            chars.append(ch)
    return "".join(chars)


def sanitize_and_cap(pw: str) -> str:
    """Replace non-printable-ASCII code points with '?' and truncate to MAX_LEN."""
    out: list[str] = []
    count = 0
    for ch in pw:
        if count >= MAX_LEN:
            break
        code = ord(ch)
        if 0x20 <= code <= 0x7E:
            out.append(ch)
        else:
            out.append("?")
        count += 1
    return "".join(out)


def normalise_leet(raw: str) -> str:
    """Lowercase ASCII raw string and apply LEET_MAP character by character."""
    lowered = _to_ascii_lower(raw)
    out: list[str] = []
    for ch in lowered:
        if ch in LEET_MAP:
            out.append(LEET_MAP[ch])
        else:
            out.append(ch)
    return "".join(out)


def _clean_token_list(raw_tokens: object) -> set[str]:
    result: set[str] = set()
    if not isinstance(raw_tokens, list):
        return result
    for item in raw_tokens:
        if isinstance(item, str):
            tok = _to_ascii_lower(item)
            if len(tok) >= 4:
                result.add(tok)
    return result


def _max_token_len(tokens: set[str]) -> int:
    max_tok = 0
    for tok in tokens:
        tok_len = len(tok)
        if tok_len > max_tok:
            max_tok = tok_len
    return max_tok


def load_lexicon(path: str | Path | None = None) -> dict[str, Any]:
    """Load shared lexicon JSON with token sets and cached max token lengths."""
    target = Path(path) if path is not None else _DEFAULT_LEXICON_PATH
    with target.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    indic_set: set[str] = set()
    categories = data.get("categories")
    if isinstance(categories, dict):
        for token_list in categories.values():
            indic_set.update(_clean_token_list(token_list))

    common_set = _clean_token_list(data.get("common_tokens"))
    return {
        "indic": indic_set,
        "common": common_set,
        "indic_max": _max_token_len(indic_set),
        "common_max": _max_token_len(common_set),
    }


def _get_cached_lexicon() -> dict[str, Any]:
    global _CACHED_LEXICON
    if _CACHED_LEXICON is None:
        _CACHED_LEXICON = load_lexicon()
    return _CACHED_LEXICON


def compute_shannon_entropy(raw: str) -> float:
    """Compute Shannon entropy in float64 using ascending code-point summation."""
    n = len(raw)
    if n == 0:
        return 0.0
    counts: dict[str, int] = {}
    for ch in raw:
        counts[ch] = counts.get(ch, 0) + 1
    distinct_chars = sorted(counts.keys(), key=ord)
    entropy = 0.0
    for ch in distinct_chars:
        p = counts[ch] / n
        entropy -= p * math.log2(p)
    return entropy


def compute_max_repeat_run(raw: str) -> int:
    """Return longest run of identical consecutive characters in raw."""
    n = len(raw)
    if n == 0:
        return 0
    best = 1
    current = 1
    for i in range(1, n):
        if raw[i] == raw[i - 1]:
            current += 1
            if current > best:
                best = current
        else:
            current = 1
    return best


def compute_longest_sequence_run(lower_raw: str) -> int:
    """Return max contiguous ascending/descending (+1 or -1) letter or digit run."""
    n = len(lower_raw)
    if n == 0:
        return 0
    best = 1
    current = 1
    direction = 0
    for i in range(1, n):
        a = lower_raw[i - 1]
        b = lower_raw[i]
        same_type = (_is_ascii_lower(a) and _is_ascii_lower(b)) or (
            _is_ascii_digit(a) and _is_ascii_digit(b)
        )
        step = ord(b) - ord(a)
        if same_type and (step == 1 or step == -1):
            if direction == step:
                current += 1
            else:
                current = 2
                direction = step
            if current > best:
                best = current
        else:
            current = 1
            direction = 0
    return best


def compute_longest_keyboard_walk(lower_raw: str) -> int:
    """Return max same-row single-direction (+1 or -1) keyboard walk length."""
    n = len(lower_raw)
    if n == 0:
        return 0
    best = 1
    current = 1
    direction = 0
    for i in range(1, n):
        pos_a = _KEYBOARD_POS.get(lower_raw[i - 1])
        pos_b = _KEYBOARD_POS.get(lower_raw[i])
        if pos_a is not None and pos_b is not None and pos_a[0] == pos_b[0]:
            step = pos_b[1] - pos_a[1]
            if step == 1 or step == -1:
                if direction == step:
                    current += 1
                else:
                    current = 2
                    direction = step
                if current > best:
                    best = current
                continue
        current = 1
        direction = 0
    return best


def _is_year_window(raw: str, start: int) -> bool:
    for offset in range(4):
        if not _is_ascii_digit(raw[start + offset]):
            return False
    year_val = int(raw[start : start + 4])
    return 1900 <= year_val <= 2099


def compute_year_features(raw: str) -> tuple[int, int, int]:
    """Return (ends_with_year, has_year_anywhere, trailing_digit_len)."""
    n = len(raw)
    ends_with_year = 1 if (n >= 4 and _is_year_window(raw, n - 4)) else 0

    has_year_anywhere = 0
    if n >= 4:
        for i in range(0, n - 3):
            if _is_year_window(raw, i):
                has_year_anywhere = 1
                break

    trailing_digit_len = 0
    idx = n - 1
    while idx >= 0 and _is_ascii_digit(raw[idx]):
        trailing_digit_len += 1
        idx -= 1

    return ends_with_year, has_year_anywhere, trailing_digit_len


def compute_leet_count(raw: str) -> int:
    """Count leet-map chars flanked by ASCII letters on both sides."""
    n = len(raw)
    if n < 3:
        return 0
    count = 0
    for i in range(1, n - 1):
        if (
            raw[i] in LEET_MAP
            and _is_ascii_letter(raw[i - 1])
            and _is_ascii_letter(raw[i + 1])
        ):
            count += 1
    return count


def compute_word_plus_suffix(raw: str) -> int:
    """Return 1 if raw is >=1 ASCII letters followed by >=1 non-letters to end."""
    n = len(raw)
    if n < 2:
        return 0
    i = 0
    while i < n and _is_ascii_letter(raw[i]):
        i += 1
    if i == 0 or i == n:
        return 0
    for j in range(i, n):
        if _is_ascii_letter(raw[j]):
            return 0
    return 1


def match_lexicon(norm: str, tokens: set[str], max_tok: int | None = None) -> tuple[int, int]:
    """Longest-first non-overlapping substring match on norm (Section 2.2)."""
    n = len(norm)
    if n < 4 or not tokens:
        return 0, 0
    resolved_max = _max_token_len(tokens) if max_tok is None else max_tok
    if resolved_max < 4:
        return 0, 0

    i = 0
    covered = 0
    longest = 0
    while i < n:
        found = 0
        limit = n - i
        if resolved_max < limit:
            limit = resolved_max
        length = limit
        while length >= 4:
            if norm[i : i + length] in tokens:
                found = length
                break
            length -= 1
        if found > 0:
            covered += found
            if found > longest:
                longest = found
            i += found
        else:
            i += 1
    return covered, longest


def _to_f32(value: float | int) -> float:
    return float(np.float32(value))


def extract(pw: str, lexicon: dict[str, Any] | None = None) -> list[float]:
    """Extract the 24 float32-cast features for password pw."""
    lex = _get_cached_lexicon() if lexicon is None else lexicon
    indic_set = lex.get("indic", set())
    common_set = lex.get("common", set())
    indic_max = lex.get("indic_max")
    if indic_max is None:
        indic_max = _max_token_len(indic_set)
    common_max = lex.get("common_max")
    if common_max is None:
        common_max = _max_token_len(common_set)

    raw = sanitize_and_cap(pw)
    n = len(raw)
    if n == 0:
        return [0.0] * 24

    n_lower = 0
    n_upper = 0
    n_digit = 0
    distinct_chars: set[str] = set()
    for ch in raw:
        distinct_chars.add(ch)
        if _is_ascii_lower(ch):
            n_lower += 1
        elif _is_ascii_upper(ch):
            n_upper += 1
        elif _is_ascii_digit(ch):
            n_digit += 1

    n_symbol = n - n_lower - n_upper - n_digit
    n_classes = (
        (1 if n_lower > 0 else 0)
        + (1 if n_upper > 0 else 0)
        + (1 if n_digit > 0 else 0)
        + (1 if n_symbol > 0 else 0)
    )
    pool = (
        26 * (1 if n_lower > 0 else 0)
        + 26 * (1 if n_upper > 0 else 0)
        + 10 * (1 if n_digit > 0 else 0)
        + 33 * (1 if n_symbol > 0 else 0)
    )
    naive_entropy_bits = n * math.log2(pool) if pool > 0 else 0.0

    shannon_entropy = compute_shannon_entropy(raw)
    max_repeat_run = compute_max_repeat_run(raw)
    unique_char_ratio = len(distinct_chars) / n

    lower_raw = _to_ascii_lower(raw)
    longest_sequence_run = compute_longest_sequence_run(lower_raw)
    longest_keyboard_walk = compute_longest_keyboard_walk(lower_raw)

    ends_with_year, has_year_anywhere, trailing_digit_len = compute_year_features(raw)
    leet_count = compute_leet_count(raw)
    word_plus_suffix = compute_word_plus_suffix(raw)
    capitalised_first_only = 1 if (n >= 2 and _is_ascii_upper(raw[0]) and n_upper == 1) else 0

    norm = normalise_leet(raw)
    indic_covered, longest_indic_len = match_lexicon(norm, indic_set, indic_max)
    has_indic_token = 1 if longest_indic_len > 0 else 0
    indic_coverage = indic_covered / n

    common_covered, longest_common_len = match_lexicon(norm, common_set, common_max)
    has_common_token = 1 if longest_common_len > 0 else 0
    common_coverage = common_covered / n

    raw_values: list[float | int] = [
        n,
        naive_entropy_bits,
        n_lower,
        n_upper,
        n_digit,
        n_symbol,
        n_classes,
        shannon_entropy,
        max_repeat_run,
        unique_char_ratio,
        longest_sequence_run,
        longest_keyboard_walk,
        ends_with_year,
        has_year_anywhere,
        trailing_digit_len,
        leet_count,
        word_plus_suffix,
        capitalised_first_only,
        has_indic_token,
        indic_coverage,
        longest_indic_len,
        has_common_token,
        common_coverage,
        longest_common_len,
    ]
    return [_to_f32(val) for val in raw_values]


def _main() -> None:
    pw = sys.argv[1] if len(sys.argv) > 1 else ""
    values = extract(pw)
    for name, val in zip(FEATURE_NAMES, values):
        print(f"{name}: {val}")


if __name__ == "__main__":
    _main()
