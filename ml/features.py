"""Deterministic Python feature extractor matching docs/08-contracts.md Sections 2.1-2.5 and 5.3-5.4.

Owner: Member 2
Inputs: password string, shared/lexicon.json (70% split), shared/dict_ranks.json (cleaned),
        shared/indic_trigrams.json
Outputs: list of 38 float32-cast Python floats
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any
import numpy as np

FEATURE_SPEC_VERSION: str = "1.2"
MAX_LEN: int = 128
DICT_RANK_SENTINEL: float = 6.0
_FACTORIALS: tuple[int, ...] = (1, 1, 2, 6, 24, 120, 720)
_DAYS_IN_MONTH: tuple[int, ...] = (0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
_VOWELS: frozenset[str] = frozenset(("a", "e", "i", "o", "u"))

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
    "norm_word_plus_suffix",
    "is_alpha_only",
    "n_class_transitions",
    "has_indic_token",
    "indic_coverage",
    "longest_indic_token_len",
    "has_common_token",
    "common_coverage",
    "longest_common_token_len",
    "dict_best_log10_rank",
    "dict_char_coverage",
    "est_log10_guesses",
    "uncovered_bruteforce_bits",
    "has_dob_pattern",
    "digit_unique_ratio",
    "max_chunk_repeat",
    "indic_trigram_llr",
    "longest_alpha_run_len",
    "indic_trigram_max_window_llr",
    "pronounceability_cv_ratio",
]

FEATURE_GROUPS: dict[str, list[int]] = {
    "Length": [0, 1],
    "CharClasses": [2, 3, 4, 5, 6],
    "Entropy": [7],
    "RepeatsSequences": [8, 9, 10],
    "KeyboardWalk": [11],
    "YearsSuffix": [12, 13, 14],
    "Leetspeak": [15],
    "Structure": [16, 17, 18, 19, 20],
    "IndicLexicon": [21, 22, 23],
    "CommonTokens": [24, 25, 26],
    "DictFrequency": [27, 28, 29, 30],
    "NumericPatterns": [31, 32, 33],
    "IndicNameLikeness": [34, 35, 36, 37],
}

_DEFAULT_LEXICON_PATH: Path = Path(__file__).resolve().parent.parent / "shared" / "lexicon.json"
_DEFAULT_DICT_RANKS_PATH: Path = Path(__file__).resolve().parent.parent / "shared" / "dict_ranks.json"
_DEFAULT_INDIC_TRIGRAMS_PATH: Path = (
    Path(__file__).resolve().parent.parent / "shared" / "indic_trigrams.json"
)
_CACHED_LEXICON: dict[str, Any] | None = None
_CACHED_DICT_RANKS: dict[str, Any] | None = None
_CACHED_INDIC_TRIGRAMS: dict[str, Any] | None = None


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


def load_dict_ranks(path: str | Path | None = None) -> dict[str, Any]:
    """Load cleaned dictionary rank map (len >= 3 lowercase [a-z]+ -> 1-based int rank)."""
    target = Path(path) if path is not None else _DEFAULT_DICT_RANKS_PATH
    with target.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    raw_ranks = data.get("ranks") if isinstance(data, dict) else None
    ranks: dict[str, int] = {}
    max_tok = 0
    if isinstance(raw_ranks, dict):
        for k, v in raw_ranks.items():
            if isinstance(k, str) and isinstance(v, (int, float)) and v >= 1:
                tok = _to_ascii_lower(k)
                if len(tok) >= 3 and all(_is_ascii_lower(c) for c in tok):
                    ranks[tok] = int(v)
                    if len(tok) > max_tok:
                        max_tok = len(tok)
    return {"ranks": ranks, "max_tok": max_tok}


def _get_cached_dict_ranks() -> dict[str, Any]:
    global _CACHED_DICT_RANKS
    if _CACHED_DICT_RANKS is None:
        _CACHED_DICT_RANKS = load_dict_ranks()
    return _CACHED_DICT_RANKS


def load_indic_trigrams(path: str | Path | None = None) -> dict[str, Any]:
    """Load Indic trigram log-likelihood-ratio lookup table."""
    target = Path(path) if path is not None else _DEFAULT_INDIC_TRIGRAMS_PATH
    with target.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    raw_llr = data.get("llr") if isinstance(data, dict) else None
    llr: dict[str, float] = {}
    if isinstance(raw_llr, dict):
        for k, v in raw_llr.items():
            if isinstance(k, str) and len(k) == 3 and isinstance(v, (int, float)):
                llr[k] = float(v)
    default_llr = float(data.get("default_llr", 0.0)) if isinstance(data, dict) else 0.0
    return {"llr": llr, "default_llr": default_llr}


def _get_cached_indic_trigrams() -> dict[str, Any]:
    global _CACHED_INDIC_TRIGRAMS
    if _CACHED_INDIC_TRIGRAMS is None:
        _CACHED_INDIC_TRIGRAMS = load_indic_trigrams()
    return _CACHED_INDIC_TRIGRAMS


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


def _char_pool_size(text: str) -> int:
    has_l = False
    has_u = False
    has_d = False
    has_s = False
    for ch in text:
        if _is_ascii_lower(ch):
            has_l = True
        elif _is_ascii_upper(ch):
            has_u = True
        elif _is_ascii_digit(ch):
            has_d = True
        else:
            has_s = True
    return (
        (26 if has_l else 0)
        + (26 if has_u else 0)
        + (10 if has_d else 0)
        + (33 if has_s else 0)
    )


def compute_dict_and_estimator(
    raw: str,
    norm: str,
    lower_raw: str,
    dict_ranks: dict[str, Any],
    lexicon: dict[str, Any] | None = None,
) -> tuple[float, float, float, float]:
    """Compute (dict_best_log10_rank, dict_char_coverage, est_log10_guesses, uncovered_bruteforce_bits)."""
    n = len(raw)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0

    ranks: dict[str, int] = dict_ranks.get("ranks") or {}
    max_tok_raw = dict_ranks.get("max_tok")
    dict_max = int(max_tok_raw) if isinstance(max_tok_raw, int) else _max_token_len(set(ranks))
    indic_set: set[str] = lexicon.get("indic", set()) if lexicon else set()
    common_set: set[str] = lexicon.get("common", set()) if lexicon else set()
    indic_max = (
        int(lexicon["indic_max"])
        if (lexicon and lexicon.get("indic_max") is not None)
        else _max_token_len(indic_set)
    )
    common_max = (
        int(lexicon["common_max"])
        if (lexicon and lexicon.get("common_max") is not None)
        else _max_token_len(common_set)
    )
    max_tok = max(dict_max, indic_max, common_max)

    def _lookup_rank(sub: str, length: int) -> int | None:
        r = ranks.get(sub)
        if length >= 4 and (sub in indic_set or sub in common_set):
            if r is None or r > 500:
                return 500
        return r

    pool_all = _char_pool_size(raw)
    bf_char_log10 = math.log10(pool_all) if pool_all > 1 else math.log10(2.0)

    best_log10_rank = DICT_RANK_SENTINEL
    est_seg_log10 = 0.0
    n_segs = 0
    uncovered_chars: list[str] = []

    i = 0
    while i < n:
        best_gain = 0.0
        best_len = 0
        best_cost = 0.0

        # 1) Year (4 digits 1900..2099)
        if i + 4 <= n and _is_year_window(raw, i):
            cost = math.log10(200.0)
            gain = 4.0 * bf_char_log10 - cost
            if gain > best_gain:
                best_gain = gain
                best_len = 4
                best_cost = cost

        # 2) Repeat run >= 3 in raw
        r_len = 1
        while i + r_len < n and raw[i + r_len] == raw[i]:
            r_len += 1
        if r_len >= 3:
            cost = math.log10((pool_all if pool_all > 2 else 2) * r_len)
            gain = r_len * bf_char_log10 - cost
            if gain > best_gain:
                best_gain = gain
                best_len = r_len
                best_cost = cost

        # 3) Monotonic sequence run >= 3 on lower_raw
        if i + 3 <= n:
            a = lower_raw[i]
            b = lower_raw[i + 1]
            same_t = (_is_ascii_lower(a) and _is_ascii_lower(b)) or (
                _is_ascii_digit(a) and _is_ascii_digit(b)
            )
            step = ord(b) - ord(a)
            if same_t and (step == 1 or step == -1):
                s_len = 2
                while i + s_len < n:
                    pa = lower_raw[i + s_len - 1]
                    pb = lower_raw[i + s_len]
                    same2 = (_is_ascii_lower(pa) and _is_ascii_lower(pb)) or (
                        _is_ascii_digit(pa) and _is_ascii_digit(pb)
                    )
                    if same2 and (ord(pb) - ord(pa) == step):
                        s_len += 1
                    else:
                        break
                if s_len >= 3:
                    cost = math.log10(26.0 * s_len)
                    gain = s_len * bf_char_log10 - cost
                    if gain > best_gain:
                        best_gain = gain
                        best_len = s_len
                        best_cost = cost

        # 4) Lexicon-aware dictionary substring match len >= 3 on norm (longest down to 3)
        if max_tok >= 3:
            lim = n - i
            if max_tok < lim:
                lim = max_tok
            for length in range(lim, 2, -1):
                rank = _lookup_rank(norm[i : i + length], length)
                if rank is not None:
                    lr = math.log10(rank)
                    if lr < best_log10_rank:
                        best_log10_rank = lr
                    has_up = False
                    has_lo = False
                    has_lt = False
                    for pos in range(i, i + length):
                        ch = raw[pos]
                        if _is_ascii_upper(ch):
                            has_up = True
                        elif _is_ascii_lower(ch):
                            has_lo = True
                        if ch in LEET_MAP:
                            has_lt = True
                    pen = (0.45 if (has_up and has_lo) else 0.0) + (0.6 if has_lt else 0.0)
                    cost = lr + pen
                    gain = length * bf_char_log10 - cost
                    if gain > best_gain:
                        best_gain = gain
                        best_len = length
                        best_cost = cost

        if best_len > 0:
            est_seg_log10 += best_cost
            n_segs += 1
            i += best_len
        else:
            uncovered_chars.append(raw[i])
            i += 1

    # Pure longest-first non-overlapping dictionary scan for coverage and remainder bits
    f1_covered = 0
    f1_uncov_chars: list[str] = []
    if max_tok >= 3:
        j = 0
        while j < n:
            found = 0
            lim = n - j
            if max_tok < lim:
                lim = max_tok
            for length in range(lim, 2, -1):
                rank = _lookup_rank(norm[j : j + length], length)
                if rank is not None:
                    lr = math.log10(rank)
                    if lr < best_log10_rank:
                        best_log10_rank = lr
                    found = length
                    break
            if found > 0:
                f1_covered += found
                j += found
            else:
                f1_uncov_chars.append(raw[j])
                j += 1
    else:
        f1_uncov_chars = list(raw)

    dict_char_coverage = f1_covered / n
    if f1_uncov_chars:
        pool_uncov = _char_pool_size("".join(f1_uncov_chars))
        uncovered_bruteforce_bits = len(f1_uncov_chars) * math.log2(pool_uncov) if pool_uncov > 0 else 0.0
    else:
        uncovered_bruteforce_bits = 0.0

    if uncovered_chars:
        pool_u = _char_pool_size("".join(uncovered_chars))
        est_seg_log10 += len(uncovered_chars) * math.log10(pool_u if pool_u > 2 else 2)
        n_segs += 1
    if n_segs > 1:
        idx = n_segs if n_segs < 6 else 6
        est_seg_log10 += math.log10(_FACTORIALS[idx])
    bf_all = n * math.log10(pool_all if pool_all > 2 else 2)
    est_log10_guesses = est_seg_log10 if est_seg_log10 < bf_all else bf_all

    return best_log10_rank, dict_char_coverage, est_log10_guesses, uncovered_bruteforce_bits


def _norm_leet_single_digits(raw: str) -> str:
    """Lowercase and map leet chars, preserving consecutive multi-digit runs (len >= 2)."""
    lower = _to_ascii_lower(raw)
    out: list[str] = []
    n = len(lower)
    i = 0
    while i < n:
        ch = lower[i]
        if _is_ascii_digit(ch):
            j = i
            while j < n and _is_ascii_digit(lower[j]):
                j += 1
            if j - i >= 2:
                out.append(lower[i:j])
            else:
                out.append(LEET_MAP.get(ch, ch))
            i = j
        else:
            out.append(LEET_MAP.get(ch, ch))
            i += 1
    return "".join(out)


def compute_indic_extended(
    raw: str,
    indic_trigrams: dict[str, Any],
) -> tuple[float, int, float, float]:
    """Compute (indic_trigram_llr, longest_alpha_run_len, indic_trigram_max_window_llr, pronounceability_cv_ratio)."""
    if not raw:
        return 0.0, 0, 0.0, 0.0
    norm_clean = _norm_leet_single_digits(raw)
    n = len(norm_clean)
    best_run = ""
    i = 0
    while i < n:
        if _is_ascii_lower(norm_clean[i]):
            j = i + 1
            while j < n and _is_ascii_lower(norm_clean[j]):
                j += 1
            if j - i > len(best_run):
                best_run = norm_clean[i:j]
            i = j
        else:
            i += 1

    rlen = len(best_run)
    if rlen < 2:
        return 0.0, rlen, 0.0, 0.0

    llr_map: dict[str, float] = indic_trigrams.get("llr") or {}
    default_llr = float(indic_trigrams.get("default_llr", 0.0))
    padded = f"^{best_run}$"
    count = len(padded) - 2
    tri_vals: list[float] = []
    total = 0.0
    for idx in range(count):
        val = llr_map.get(padded[idx : idx + 3], default_llr)
        tri_vals.append(val)
        total += val
    mean_llr = total / count

    if count <= 4:
        max_win_llr = mean_llr
    else:
        win_sum = tri_vals[0] + tri_vals[1] + tri_vals[2] + tri_vals[3]
        max_sum = win_sum
        for idx in range(4, count):
            win_sum += tri_vals[idx] - tri_vals[idx - 4]
            if win_sum > max_sum:
                max_sum = win_sum
        max_win_llr = max_sum / 4.0

    cv_pairs = 0
    for idx in range(rlen - 1):
        v1 = best_run[idx] in _VOWELS
        v2 = best_run[idx + 1] in _VOWELS
        if v1 != v2:
            cv_pairs += 1
    cv_ratio = cv_pairs / (rlen - 1)

    return mean_llr, rlen, max_win_llr, cv_ratio


def compute_indic_name_likeness(
    raw: str,
    indic_trigrams: dict[str, Any],
) -> tuple[float, int]:
    """Compute (indic_trigram_llr, longest_alpha_run_len) on raw."""
    mean_llr, rlen, _max_win, _cv = compute_indic_extended(raw, indic_trigrams)
    return mean_llr, rlen


def compute_norm_word_plus_suffix(raw: str) -> int:
    """Return 1 if raw starts with [A-Za-z] and _norm_leet_single_digits(raw) is letters then non-letters."""
    n = len(raw)
    if n < 2 or not _is_ascii_letter(raw[0]):
        return 0
    if compute_word_plus_suffix(raw) == 1:
        return 1
    norm_clean = _norm_leet_single_digits(raw)
    m = len(norm_clean)
    i = 0
    while i < m and _is_ascii_lower(norm_clean[i]):
        i += 1
    if i == 0 or i == m:
        return 0
    for j in range(i, m):
        if _is_ascii_lower(norm_clean[j]):
            return 0
    return 1


def _char_class_id(ch: str) -> int:
    if _is_ascii_lower(ch):
        return 0
    if _is_ascii_upper(ch):
        return 1
    if _is_ascii_digit(ch):
        return 2
    return 3


def compute_n_class_transitions(raw: str) -> float:
    """Return fraction of adjacent pairs in raw with differing ASCII class."""
    n = len(raw)
    if n <= 1:
        return 0.0
    changes = 0
    prev = _char_class_id(raw[0])
    for i in range(1, n):
        cur = _char_class_id(raw[i])
        if cur != prev:
            changes += 1
            prev = cur
    return changes / (n - 1)


def _is_valid_dm(day: int, month: int) -> bool:
    return 1 <= month <= 12 and 1 <= day <= _DAYS_IN_MONTH[month]


def _parse_digits(s: str, start: int, length: int) -> int:
    val = 0
    for k in range(length):
        val = val * 10 + (ord(s[start + k]) - 0x30)
    return val


def compute_has_dob_pattern(raw: str) -> int:
    """Return 1 if raw contains a valid DDMMYYYY, YYYYMMDD, DDMMYY, or separated date."""
    n = len(raw)
    if n < 6:
        return 0

    i = 0
    while i < n:
        if _is_ascii_digit(raw[i]):
            j = i + 1
            while j < n and _is_ascii_digit(raw[j]):
                j += 1
            rlen = j - i
            if rlen == 8:
                dd = _parse_digits(raw, i, 2)
                mm = _parse_digits(raw, i + 2, 2)
                yyyy = _parse_digits(raw, i + 4, 4)
                if _is_valid_dm(dd, mm) and 1940 <= yyyy <= 2029:
                    return 1
                yyyy2 = _parse_digits(raw, i, 4)
                mm2 = _parse_digits(raw, i + 4, 2)
                dd2 = _parse_digits(raw, i + 6, 2)
                if 1940 <= yyyy2 <= 2029 and _is_valid_dm(dd2, mm2):
                    return 1
            elif rlen == 6:
                dd = _parse_digits(raw, i, 2)
                mm = _parse_digits(raw, i + 2, 2)
                if _is_valid_dm(dd, mm):
                    return 1
            i = j
        else:
            i += 1

    for idx in range(n):
        if not _is_ascii_digit(raw[idx]):
            continue
        if idx > 0 and _is_ascii_digit(raw[idx - 1]):
            continue
        if idx + 7 < n and raw[idx + 2] in ("/", "-", ".") and raw[idx + 5] == raw[idx + 2]:
            if (
                _is_ascii_digit(raw[idx + 1])
                and _is_ascii_digit(raw[idx + 3])
                and _is_ascii_digit(raw[idx + 4])
                and _is_ascii_digit(raw[idx + 6])
                and _is_ascii_digit(raw[idx + 7])
            ):
                dd = _parse_digits(raw, idx, 2)
                mm = _parse_digits(raw, idx + 3, 2)
                if _is_valid_dm(dd, mm):
                    if (
                        idx + 9 < n
                        and _is_ascii_digit(raw[idx + 8])
                        and _is_ascii_digit(raw[idx + 9])
                        and (idx + 10 == n or not _is_ascii_digit(raw[idx + 10]))
                    ):
                        yyyy = _parse_digits(raw, idx + 6, 4)
                        if 1940 <= yyyy <= 2029:
                            return 1
                    elif idx + 8 == n or not _is_ascii_digit(raw[idx + 8]):
                        return 1
        if idx + 9 < n and raw[idx + 4] in ("/", "-", ".") and raw[idx + 7] == raw[idx + 4]:
            if (
                all(_is_ascii_digit(raw[idx + k]) for k in (1, 2, 3, 5, 6, 8, 9))
                and (idx + 10 == n or not _is_ascii_digit(raw[idx + 10]))
            ):
                yyyy = _parse_digits(raw, idx, 4)
                mm = _parse_digits(raw, idx + 5, 2)
                dd = _parse_digits(raw, idx + 8, 2)
                if 1940 <= yyyy <= 2029 and _is_valid_dm(dd, mm):
                    return 1
    return 0


def compute_max_chunk_repeat(lower_raw: str) -> int:
    """Return max contiguous char coverage (>= 4) of a repeated 2- or 3-char unit."""
    n = len(lower_raw)
    if n < 4:
        return 0
    best = 0
    for unit_len in (2, 3):
        if n < 2 * unit_len:
            continue
        for i in range(0, n - 2 * unit_len + 1):
            unit = lower_raw[i : i + unit_len]
            pos = i + unit_len
            while pos + unit_len <= n and lower_raw[pos : pos + unit_len] == unit:
                pos += unit_len
            cov = pos - i
            if cov >= 2 * unit_len and cov > best:
                best = cov
    return best


def _to_f32(value: float | int) -> float:
    return float(np.float32(value))


def extract(
    pw: str,
    lexicon: dict[str, Any] | None = None,
    dict_ranks: dict[str, Any] | None = None,
    indic_trigrams: dict[str, Any] | None = None,
) -> list[float]:
    """Extract the 38 float32-cast features for password pw."""
    lex = _get_cached_lexicon() if lexicon is None else lexicon
    resolved_dict = (
        dict_ranks
        if dict_ranks is not None
        else (lex.get("dict_ranks") if "dict_ranks" in lex else _get_cached_dict_ranks())
    )
    resolved_trig = (
        indic_trigrams
        if indic_trigrams is not None
        else (
            lex.get("indic_trigrams")
            if "indic_trigrams" in lex
            else _get_cached_indic_trigrams()
        )
    )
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
        return [0.0] * 38

    n_lower = 0
    n_upper = 0
    n_digit = 0
    distinct_chars: set[str] = set()
    distinct_digits: set[str] = set()
    for ch in raw:
        distinct_chars.add(ch)
        if _is_ascii_lower(ch):
            n_lower += 1
        elif _is_ascii_upper(ch):
            n_upper += 1
        elif _is_ascii_digit(ch):
            n_digit += 1
            distinct_digits.add(ch)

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

    norm_word_plus_suffix = compute_norm_word_plus_suffix(raw)
    is_alpha_only = 1 if (n > 0 and n_digit == 0 and n_symbol == 0) else 0
    n_class_transitions = compute_n_class_transitions(raw)

    norm = normalise_leet(raw)
    indic_covered, longest_indic_len = match_lexicon(norm, indic_set, indic_max)
    has_indic_token = 1 if longest_indic_len > 0 else 0
    indic_coverage = indic_covered / n

    common_covered, longest_common_len = match_lexicon(norm, common_set, common_max)
    has_common_token = 1 if longest_common_len > 0 else 0
    common_coverage = common_covered / n

    dict_rank, dict_cov, est_guesses, uncov_bits = compute_dict_and_estimator(
        raw, norm, lower_raw, resolved_dict, lex
    )
    has_dob_pattern = compute_has_dob_pattern(raw)
    digit_unique_ratio = (len(distinct_digits) / n_digit) if n_digit > 0 else 0.0
    max_chunk_repeat = compute_max_chunk_repeat(lower_raw)
    indic_llr, longest_alpha_run, max_win_llr, cv_ratio = compute_indic_extended(
        raw, resolved_trig
    )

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
        norm_word_plus_suffix,
        is_alpha_only,
        n_class_transitions,
        has_indic_token,
        indic_coverage,
        longest_indic_len,
        has_common_token,
        common_coverage,
        longest_common_len,
        dict_rank,
        dict_cov,
        est_guesses,
        uncov_bits,
        has_dob_pattern,
        digit_unique_ratio,
        max_chunk_repeat,
        indic_llr,
        longest_alpha_run,
        max_win_llr,
        cv_ratio,
    ]
    return [_to_f32(val) for val in raw_values]


def _main() -> None:
    pw = sys.argv[1] if len(sys.argv) > 1 else ""
    values = extract(pw)
    for name, val in zip(FEATURE_NAMES, values):
        print(f"{name}: {val}")


if __name__ == "__main__":
    _main()
