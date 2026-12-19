"""Unit and differential tests for ml/features.py against docs/08-contracts.md."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import random
import numpy as np
import pytest

from ml import features

FIXTURE_LEXICON: dict[str, set[str]] = {
    "indic": {"belagavi", "bengaluru", "kannada"},
    "common": {"password", "welcome", "iloveyou"},
}

IDX: dict[str, int] = {name: i for i, name in enumerate(features.FEATURE_NAMES)}


def _extract(pw: str, lex: dict[str, set[str]] = FIXTURE_LEXICON) -> list[float]:
    return features.extract(pw, lexicon=lex)


def _ref_shannon_entropy(raw: str) -> float:
    if not raw:
        return 0.0
    n = len(raw)
    total = 0.0
    for code in range(0x20, 0x7F):
        ch = chr(code)
        cnt = raw.count(ch)
        if cnt > 0:
            p = cnt / n
            total -= p * math.log2(p)
    return float(np.float32(total))


def _ref_max_repeat_run(raw: str) -> float:
    if not raw:
        return 0.0
    best = 1
    n = len(raw)
    for i in range(n):
        for j in range(i + 1, n + 1):
            sub = raw[i:j]
            if len(set(sub)) == 1 and len(sub) > best:
                best = len(sub)
    return float(np.float32(best))


def _ref_longest_sequence_run(raw: str) -> float:
    if not raw:
        return 0.0
    s = raw.lower()
    n = len(s)
    best = 1
    for i in range(n):
        for j in range(i + 2, n + 1):
            sub = s[i:j]
            diffs = {ord(sub[k + 1]) - ord(sub[k]) for k in range(len(sub) - 1)}
            all_letters = all("a" <= c <= "z" for c in sub)
            all_digits = all("0" <= c <= "9" for c in sub)
            if (all_letters or all_digits) and (diffs == {1} or diffs == {-1}):
                if len(sub) > best:
                    best = len(sub)
    return float(np.float32(best))


def _ref_longest_keyboard_walk(raw: str) -> float:
    if not raw:
        return 0.0
    rows = ["1234567890", "qwertyuiop", "asdfghjkl", "zxcvbnm"]
    pos = {ch: (r, c) for r, row in enumerate(rows) for c, ch in enumerate(row)}
    s = raw.lower()
    n = len(s)
    best = 1
    for i in range(n):
        for j in range(i + 2, n + 1):
            sub = s[i:j]
            if any(c not in pos for c in sub):
                continue
            row_set = {pos[c][0] for c in sub}
            if len(row_set) != 1:
                continue
            diffs = {pos[sub[k + 1]][1] - pos[sub[k]][1] for k in range(len(sub) - 1)}
            if diffs == {1} or diffs == {-1}:
                if len(sub) > best:
                    best = len(sub)
    return float(np.float32(best))


def test_structure_and_invariants(tmp_path: Path) -> None:
    assert len(features.FEATURE_NAMES) == 38
    assert len(set(features.FEATURE_NAMES)) == 38
    assert len(features.FEATURE_GROUPS) == 13

    covered: list[int] = []
    for group_name, indices in features.FEATURE_GROUPS.items():
        assert len(indices) >= 1, group_name
        assert indices == list(range(indices[0], indices[-1] + 1)), f"{group_name} not contiguous"
        covered.extend(indices)
    assert covered == list(range(38))

    vec1 = _extract("Belagavi@2005")
    vec2 = _extract("Belagavi@2005")
    assert len(vec1) == 38
    assert vec1 == vec2
    for val in vec1:
        assert isinstance(val, float)
        assert math.isfinite(val)
        assert val == float(np.float32(val))

    source = Path(features.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "zxcvbn" not in imported
    assert "zxcvbn" not in source.replace("zxcvbnm", "")
    assert "lexicon_full" not in source

    default_lex = features.load_lexicon()
    assert isinstance(default_lex, dict)
    assert "indic" in default_lex and "common" in default_lex
    for key in ("indic", "common"):
        token_set = default_lex[key]
        assert isinstance(token_set, set)
        for tok in token_set:
            assert len(tok) >= 4
            assert all("a" <= ch <= "z" for ch in tok)

    # Loader lowercases and drops tokens shorter than 4
    custom_path = tmp_path / "lex.json"
    custom_path.write_text(
        json.dumps(
            {
                "categories": {"indian_cities": ["Belagavi", "goa"]},
                "common_tokens": ["Password", "abc"],
            }
        ),
        encoding="utf-8",
    )
    loaded = features.load_lexicon(custom_path)
    assert loaded["indic"] == {"belagavi"}
    assert loaded["common"] == {"password"}
    assert loaded["indic_max"] == 8
    assert loaded["common_max"] == 8


def test_edge_inputs() -> None:
    assert _extract("") == [0.0] * 38

    single = _extract("a")
    assert single[IDX["length"]] == 1.0
    assert single[IDX["n_lower"]] == 1.0
    assert single[IDX["n_classes"]] == 1.0
    assert single[IDX["shannon_entropy"]] == 0.0
    assert single[IDX["max_repeat_run"]] == 1.0
    assert single[IDX["unique_char_ratio"]] == 1.0
    assert single[IDX["longest_sequence_run"]] == 1.0
    assert single[IDX["longest_keyboard_walk"]] == 1.0
    assert single[IDX["word_plus_suffix"]] == 0.0
    assert single[IDX["capitalised_first_only"]] == 0.0

    rep = _extract("aaaa")
    assert rep[IDX["max_repeat_run"]] == 4.0
    assert rep[IDX["unique_char_ratio"]] == 0.25
    assert rep[IDX["shannon_entropy"]] == 0.0

    syms = _extract("!@#$%")
    assert syms[IDX["n_classes"]] == 1.0
    assert syms[IDX["n_symbol"]] == 5.0

    emoji2 = _extract("😀😀")
    assert emoji2[IDX["length"]] == 2.0
    assert emoji2[IDX["n_symbol"]] == 2.0
    assert emoji2[IDX["shannon_entropy"]] == 0.0
    assert emoji2 == _extract("??")

    assert _extract("a😀b") == _extract("a?b")

    combining = _extract("e\u0301")
    assert combining[IDX["length"]] == 2.0
    assert combining[IDX["n_lower"]] == 1.0
    assert combining[IDX["n_symbol"]] == 1.0
    assert combining == _extract("e?")

    assert _extract("a\tb\nc") == _extract("a?b?c")
    assert _extract("a" * 200)[IDX["length"]] == 128.0
    assert _extract("😀" * 200)[IDX["length"]] == 128.0


def test_hand_calculated_entropy() -> None:
    assert _extract("ab")[IDX["shannon_entropy"]] == 1.0
    assert _extract("abcd")[IDX["shannon_entropy"]] == 2.0
    assert _extract("aabb")[IDX["shannon_entropy"]] == 1.0
    assert _extract("aaaa")[IDX["shannon_entropy"]] == 0.0
    assert _extract("abcd")[IDX["naive_entropy_bits"]] == pytest.approx(
        float(np.float32(4.0 * math.log2(26))), abs=1e-6
    )

    pw123 = _extract("Password@123")
    assert pw123[IDX["naive_entropy_bits"]] == pytest.approx(78.838264, abs=1e-6)
    assert pw123[IDX["shannon_entropy"]] == pytest.approx(3.4182959, abs=1e-6)


def test_worked_example_password_at_123() -> None:
    vec = _extract("Password@123")
    expected_1_to_18 = [
        12.0,
        float(np.float32(12.0 * math.log2(95))),
        7.0,
        1.0,
        3.0,
        1.0,
        4.0,
        3.4182959,
        2.0,
        0.9166667,
        3.0,
        3.0,
        0.0,
        0.0,
        3.0,
        0.0,
        1.0,
        1.0,
    ]
    assert vec[:18] == pytest.approx(expected_1_to_18, abs=1e-6)


@pytest.mark.parametrize(
    ("pw", "expected"),
    [
        ("abc", 3.0),
        ("321", 3.0),
        ("aba", 2.0),
        ("abab", 2.0),
        ("abcba", 3.0),
        ("a1b2", 1.0),
        ("xyz{", 3.0),
        ("9:;", 1.0),
        ("aBc", 3.0),
    ],
)
def test_sequences(pw: str, expected: float) -> None:
    assert _extract(pw)[IDX["longest_sequence_run"]] == expected


@pytest.mark.parametrize(
    ("pw", "expected"),
    [
        ("qwe", 3.0),
        ("poi", 3.0),
        ("asdf", 4.0),
        ("1234", 4.0),
        ("qaz", 1.0),
        ("qwewq", 3.0),
        ("Password@123", 3.0),
    ],
)
def test_keyboard_walks(pw: str, expected: float) -> None:
    assert _extract(pw)[IDX["longest_keyboard_walk"]] == expected


def test_years_and_trailing_digits() -> None:
    v1 = _extract("abc1999")
    assert v1[IDX["ends_with_year"]] == 1.0
    assert v1[IDX["has_year_anywhere"]] == 1.0
    assert v1[IDX["trailing_digit_len"]] == 4.0

    for out_of_range in ("1899", "2100"):
        v = _extract(out_of_range)
        assert v[IDX["ends_with_year"]] == 0.0
        assert v[IDX["has_year_anywhere"]] == 0.0

    v_mid = _extract("x2005y")
    assert v_mid[IDX["has_year_anywhere"]] == 1.0
    assert v_mid[IDX["ends_with_year"]] == 0.0
    assert v_mid[IDX["trailing_digit_len"]] == 0.0

    v_five = _extract("20055")
    assert v_five[IDX["has_year_anywhere"]] == 1.0
    assert v_five[IDX["ends_with_year"]] == 0.0
    assert v_five[IDX["trailing_digit_len"]] == 5.0

    assert _extract("abc123")[IDX["trailing_digit_len"]] == 3.0


@pytest.mark.parametrize(
    ("pw", "expected"),
    [
        ("p4ssw0rd", 2.0),
        ("@abc", 0.0),
        ("a@", 0.0),
        ("a@b", 1.0),
        ("word1", 0.0),
        ("Password@123", 0.0),
    ],
)
def test_leet_count(pw: str, expected: float) -> None:
    assert _extract(pw)[IDX["leet_count"]] == expected


def test_structure_features() -> None:
    wps_cases = [
        ("", 0.0),
        ("password", 0.0),
        ("@123", 0.0),
        ("pass1word", 0.0),
        ("a1", 1.0),
        ("Pass!", 1.0),
    ]
    for pw, expected in wps_cases:
        assert _extract(pw)[IDX["word_plus_suffix"]] == expected, pw

    cap_cases = [
        ("Aa", 1.0),
        ("AA", 0.0),
        ("A", 0.0),
        ("aA", 0.0),
    ]
    for pw, expected in cap_cases:
        assert _extract(pw)[IDX["capitalised_first_only"]] == expected, pw


def test_lexicon_features() -> None:
    bel = _extract("Belagavi@2005")
    assert bel[IDX["length"]] == 13.0
    assert bel[IDX["n_lower"]] == 7.0
    assert bel[IDX["n_upper"]] == 1.0
    assert bel[IDX["n_digit"]] == 4.0
    assert bel[IDX["n_symbol"]] == 1.0
    assert bel[IDX["ends_with_year"]] == 1.0
    assert bel[IDX["has_year_anywhere"]] == 1.0
    assert bel[IDX["trailing_digit_len"]] == 4.0
    assert bel[IDX["leet_count"]] == 0.0
    assert bel[IDX["word_plus_suffix"]] == 1.0
    assert bel[IDX["capitalised_first_only"]] == 1.0
    assert bel[IDX["has_indic_token"]] == 1.0
    assert bel[IDX["longest_indic_token_len"]] == 8.0
    assert bel[IDX["indic_coverage"]] == pytest.approx(8.0 / 13.0, abs=1e-6)
    assert bel[IDX["has_common_token"]] == 0.0

    pw = _extract("Password@123")
    assert pw[IDX["has_common_token"]] == 1.0
    assert pw[IDX["longest_common_token_len"]] == 8.0
    assert pw[IDX["common_coverage"]] == pytest.approx(8.0 / 12.0, abs=1e-6)

    leet_pw = _extract("p4ssw0rd")
    assert leet_pw[IDX["has_common_token"]] == 1.0
    assert leet_pw[IDX["longest_common_token_len"]] == 8.0
    assert leet_pw[IDX["common_coverage"]] == 1.0

    sub_pw = _extract("xxpasswordxx")
    assert sub_pw[IDX["has_common_token"]] == 1.0
    assert sub_pw[IDX["longest_common_token_len"]] == 8.0
    assert sub_pw[IDX["common_coverage"]] == pytest.approx(8.0 / 12.0, abs=1e-6)

    short_lex = {"indic": {"pas"}, "common": {"pas"}}
    short_vec = _extract("pas", lex=short_lex)
    assert short_vec[IDX["has_indic_token"]] == 0.0
    assert short_vec[IDX["has_common_token"]] == 0.0

    empty_vec = _extract("BelagaviPassword", lex={"indic": set(), "common": set()})
    for name in (
        "has_indic_token",
        "indic_coverage",
        "longest_indic_token_len",
        "has_common_token",
        "common_coverage",
        "longest_common_token_len",
    ):
        assert empty_vec[IDX[name]] == 0.0

    both_lex = {"indic": {"kannada"}, "common": {"kannada"}}
    both_vec = _extract("kannada123", lex=both_lex)
    assert both_vec[IDX["has_indic_token"]] == 1.0
    assert both_vec[IDX["has_common_token"]] == 1.0
    assert both_vec[IDX["longest_indic_token_len"]] == 7.0
    assert both_vec[IDX["longest_common_token_len"]] == 7.0


def test_long_random_printable_ascii() -> None:
    rng = random.Random(1234)
    alphabet = [chr(c) for c in range(0x20, 0x7F)]
    pw = "".join(rng.choice(alphabet) for _ in range(100))

    v1 = _extract(pw)
    v2 = _extract(pw)
    assert v1 == v2
    assert v1[IDX["length"]] == 100.0
    assert 0.0 < v1[IDX["unique_char_ratio"]] <= 1.0
    assert v1[IDX["shannon_entropy"]] <= float(np.float32(math.log2(100))) + 1e-6


def test_differential_against_bruteforce_reference() -> None:
    rng = random.Random(2026)
    alphabet = "abc123qwe!A "
    for _ in range(500):
        length = rng.randint(0, 24)
        pw = "".join(rng.choice(alphabet) for _ in range(length))
        vec = _extract(pw)
        assert vec[IDX["shannon_entropy"]] == pytest.approx(_ref_shannon_entropy(pw), abs=1e-6), pw
        assert vec[IDX["longest_sequence_run"]] == _ref_longest_sequence_run(pw), pw
        assert vec[IDX["longest_keyboard_walk"]] == _ref_longest_keyboard_walk(pw), pw
        assert vec[IDX["max_repeat_run"]] == _ref_max_repeat_run(pw), pw


def test_dict_frequency_and_name_likeness_hand_checked() -> None:
    """Hand-checked tests for features 24..29 (DictFrequency & IndicNameLikeness)."""
    custom_dict = {"ranks": {"password": 1, "pass": 50, "sun": 120}, "max_tok": 8}
    custom_trig = {
        "llr": {"^be": 1.25, "bel": 0.75, "ela": -0.25, "la$": 0.50},
        "default_llr": 0.0,
    }

    # Unmatched password: sentinel rank = 6.0, cov = 0, uncov bits = naive_entropy_bits
    v_none = features.extract("xq7!", lexicon=FIXTURE_LEXICON, dict_ranks=custom_dict, indic_trigrams=custom_trig)
    assert v_none[IDX["dict_best_log10_rank"]] == 6.0
    assert v_none[IDX["dict_char_coverage"]] == 0.0
    assert v_none[IDX["uncovered_bruteforce_bits"]] == v_none[IDX["naive_entropy_bits"]]
    assert v_none[IDX["est_log10_guesses"]] == pytest.approx(float(np.float32(4.0 * math.log10(69))), abs=1e-6)

    # Full match rank 1 ("password"): log10(1) == 0.0, cov = 1.0, uncov = 0.0, est = 0.0
    v_pw = features.extract("password", lexicon=FIXTURE_LEXICON, dict_ranks=custom_dict, indic_trigrams=custom_trig)
    assert v_pw[IDX["dict_best_log10_rank"]] == 0.0
    assert v_pw[IDX["dict_char_coverage"]] == 1.0
    assert v_pw[IDX["uncovered_bruteforce_bits"]] == 0.0
    assert v_pw[IDX["est_log10_guesses"]] == 0.0

    # Mixed case + leet suffix ("P4ssword!9"): norm matches "password", pen = 0.45 + 0.6 = 1.05, uncov "!9" -> 2 * log2(43)
    v_leet = features.extract("P4ssword!9", lexicon=FIXTURE_LEXICON, dict_ranks=custom_dict, indic_trigrams=custom_trig)
    assert v_leet[IDX["dict_best_log10_rank"]] == 0.0
    assert v_leet[IDX["dict_char_coverage"]] == pytest.approx(float(np.float32(8.0 / 10.0)), abs=1e-6)
    assert v_leet[IDX["uncovered_bruteforce_bits"]] == pytest.approx(float(np.float32(2.0 * math.log2(43))), abs=1e-6)

    # Multi-digit preservation vs single-digit leet in IndicNameLikeness
    v_tr = features.extract("b3la1990", lexicon=FIXTURE_LEXICON, dict_ranks=custom_dict, indic_trigrams=custom_trig)
    # _norm_leet_single_digits("b3la1990") -> "bela1990", longest alpha run = "bela" (len 4)
    # ^bela$ -> ["^be", "bel", "ela", "la$"] -> mean = (1.25 + 0.75 - 0.25 + 0.50) / 4 = 0.5625
    assert v_tr[IDX["longest_alpha_run_len"]] == 4.0
    assert v_tr[IDX["indic_trigram_llr"]] == pytest.approx(0.5625, abs=1e-6)

    # Tie-break: equal-length alpha runs keep leftmost
    v_tie = features.extract("bela-xxxx", lexicon=FIXTURE_LEXICON, dict_ranks=custom_dict, indic_trigrams=custom_trig)
    assert v_tie[IDX["longest_alpha_run_len"]] == 4.0
    assert v_tie[IDX["indic_trigram_llr"]] == pytest.approx(0.5625, abs=1e-6)


def test_v12_new_features_and_failure_cases() -> None:
    """Verify v1.2 features and diagnosed failure-case signals."""
    v_mekhala = features.extract("Mekhala")
    assert v_mekhala[IDX["is_alpha_only"]] == 1.0
    assert v_mekhala[IDX["n_class_transitions"]] == pytest.approx(float(np.float32(1.0 / 6.0)), abs=1e-6)
    assert v_mekhala[IDX["pronounceability_cv_ratio"]] > 0.7

    v_vid = features.extract("Vidhyadeesh")
    assert v_vid[IDX["is_alpha_only"]] == 1.0
    assert v_vid[IDX["indic_trigram_max_window_llr"]] >= v_vid[IDX["indic_trigram_llr"]]

    v_rohit = features.extract("Rohit@2010")
    assert v_rohit[IDX["has_indic_token"]] == 1.0
    assert v_rohit[IDX["norm_word_plus_suffix"]] == 1.0
    assert v_rohit[IDX["ends_with_year"]] == 1.0
    assert v_rohit[IDX["dict_best_log10_rank"]] <= float(np.float32(math.log10(500))) + 1e-6
    assert v_rohit[IDX["est_log10_guesses"]] < 7.5

    v_leet = features.extract("R0h1t@55558989")
    assert v_leet[IDX["word_plus_suffix"]] == 0.0
    assert v_leet[IDX["norm_word_plus_suffix"]] == 1.0
    assert v_leet[IDX["max_repeat_run"]] == 4.0
    assert v_leet[IDX["max_chunk_repeat"]] == 4.0
    assert v_leet[IDX["digit_unique_ratio"]] == pytest.approx(0.5, abs=1e-6)
    assert v_leet[IDX["is_alpha_only"]] == 0.0
    assert _extract("abc55558989")[IDX["digit_unique_ratio"]] == pytest.approx(0.375, abs=1e-6)

    for dob_pw in ("Ananya@15081999", "19990815abc", "Priya_150899", "15-08-99", "15/08/1999", "1999.08.15"):
        assert _extract(dob_pw)[IDX["has_dob_pattern"]] == 1.0, dob_pw
    for non_dob in ("123456789", "31021999", "999999", "ab1234"):
        assert _extract(non_dob)[IDX["has_dob_pattern"]] == 0.0, non_dob

    assert _extract("123123")[IDX["max_chunk_repeat"]] == 6.0
    assert _extract("abab")[IDX["max_chunk_repeat"]] == 4.0
    assert _extract("abcd")[IDX["max_chunk_repeat"]] == 0.0

    v_strong = _extract("K9#mP2$xQ7!vR4")
    assert v_strong[IDX["is_alpha_only"]] == 0.0
    assert v_strong[IDX["norm_word_plus_suffix"]] == 0.0
    assert v_strong[IDX["n_class_transitions"]] > 0.75
    assert v_strong[IDX["has_dob_pattern"]] == 0.0


def test_phase_a_dp_segmentation_and_phonetic_discount() -> None:
    """Verify boundary-aware DP segmentation and phonetic discount on unseen Indic stems."""
    empty_lex: dict[str, set[str]] = {"indic": set(), "common": set()}
    empty_dict: dict[str, object] = {"ranks": {}, "max_tok": 0}
    trig = features.load_indic_trigrams()

    # Cross-boundary short leet token ('@be' -> 'abe') must not steal chars from 'bengaluru'
    cross_dict = {"ranks": {"meena": 15375, "abe": 694, "bengal": 3017}, "max_tok": 6}
    v_cross = features.extract(
        "Meena@Bengaluru1995", lexicon=empty_lex, dict_ranks=cross_dict, indic_trigrams=trig
    )
    # DP covers 'meena' (5) + 'bengal' (6) = 11/19, beating greedy 'meena' (5) + 'abe' (3) = 8/19
    assert v_cross[IDX["dict_char_coverage"]] == pytest.approx(float(np.float32(11.0 / 19.0)), abs=1e-6)

    # Unseen Indic stem + year gets phonetic discount (much lower than brute-force ~20/85)
    v_unseen_yr = features.extract(
        "Belagavi@2005", lexicon=empty_lex, dict_ranks=empty_dict, indic_trigrams=trig
    )
    assert v_unseen_yr[IDX["dict_char_coverage"]] == 0.0
    assert v_unseen_yr[IDX["est_log10_guesses"]] < 9.5
    assert v_unseen_yr[IDX["uncovered_bruteforce_bits"]] < 45.0

    # Unseen Indic stem + medium suffix splits at '@' instead of failing clean-case check
    v_unseen_med = features.extract(
        "Vidyadheesh@aB3x", lexicon=empty_lex, dict_ranks=empty_dict, indic_trigrams=trig
    )
    assert v_unseen_med[IDX["est_log10_guesses"]] < 16.0
    assert v_unseen_med[IDX["uncovered_bruteforce_bits"]] < 50.0

    # Unseen Indic stem + long random suffix (D4) keeps high entropy from random tail
    v_unseen_d4 = features.extract(
        "Vidyadheesh@aB3xK9!mZ", lexicon=empty_lex, dict_ranks=empty_dict, indic_trigrams=trig
    )
    assert v_unseen_d4[IDX["est_log10_guesses"]] > 20.0
    assert v_unseen_d4[IDX["uncovered_bruteforce_bits"]] > 70.0

    # Non-pronounceable random string and mixed-case random string are NOT discounted
    v_rand = features.extract(
        "xkqzvptm@2005", lexicon=empty_lex, dict_ranks=empty_dict, indic_trigrams=trig
    )
    assert v_rand[IDX["est_log10_guesses"]] > 17.0
    assert v_rand[IDX["uncovered_bruteforce_bits"]] > 70.0

    v_mixed = features.extract(
        "aBcDeFgHiJ", lexicon=empty_lex, dict_ranks=empty_dict, indic_trigrams=trig
    )
    assert v_mixed[IDX["uncovered_bruteforce_bits"]] == v_mixed[IDX["naive_entropy_bits"]]


