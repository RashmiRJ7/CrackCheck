"""Frozen Phase 5 candidate hybrid cap rules (word-list-free, downgrade-only).

Implements the 5 generic rules frozen in scratch/rules_candidate.json.
Uses ONLY the password string and the 30 extracted feature values with
float32 (Math.fround) semantics for parity with JS.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Sequence
import numpy as np

from ml import features

FEATURE_IDX = {name: i for i, name in enumerate(features.FEATURE_NAMES)}
TIER_TO_ID = {"Weak": 0, "Moderate": 1, "Strong": 2, "Very Strong": 3}

_RE_R1 = re.compile(r"^[A-Za-z]{4,10}(19|20)[0-9]{2}$")
_RE_R2 = re.compile(r"^[A-Za-z]{4,12}[^A-Za-z0-9]?[0-9]{1,2}$")
_RE_R3 = re.compile(r"^[A-Za-z]{8,16}$")
_RE_R4 = re.compile(r"^[A-Za-z]{3,12}[_\-!@#$%^&*+=.? ][A-Za-z]{3,12}$")
_RE_R5 = re.compile(r"^[A-Za-z013457@!$]{4,11}([^A-Za-z0-9][0-9]{1,2})?$")


def _f32(val: float) -> float:
    """Match JS Math.fround(val) float32 comparison semantics."""
    return float(np.float32(val))


def _has_camel_split(pw: str) -> bool:
    for i in range(1, len(pw)):
        if ("a" <= pw[i - 1] <= "z") and ("A" <= pw[i] <= "Z"):
            return True
    return False


def load_candidate_rules(path: Path | None = None) -> dict:
    p = path or (Path(__file__).resolve().parent / "rules_candidate.json")
    return json.loads(p.read_text(encoding="utf-8"))


def evaluate_rules(pw: str, fv: np.ndarray) -> tuple[int, list[str], list[dict[str, str]]]:
    """Return (min_cap_tier_id [3=no cap], triggered_rule_ids, triggered_reasons)."""
    has_ind = _f32(fv[FEATURE_IDX["has_indic_token"]])
    llr = _f32(fv[FEATURE_IDX["indic_trigram_llr"]])
    dcov = _f32(fv[FEATURE_IDX["dict_char_coverage"]])
    n_sym = _f32(fv[FEATURE_IDX["n_symbol"]])
    n_dig = _f32(fv[FEATURE_IDX["n_digit"]])
    n_upp = _f32(fv[FEATURE_IDX["n_upper"]])
    length = _f32(fv[FEATURE_IDX["length"]])
    alpha_len = _f32(fv[FEATURE_IDX["longest_alpha_run_len"]])
    leet = _f32(fv[FEATURE_IDX["leet_count"]])

    hits: list[tuple[int, int, str, str]] = []

    if (
        has_ind == 0.0
        and llr >= _f32(0.2)
        and dcov < _f32(0.6)
        and _RE_R1.fullmatch(pw) is not None
    ):
        hits.append((
            1, 0, "R1_unseen_name_year",
            "Looks like an unfamiliar name or regional word with a 4-digit year suffix",
        ))

    if (
        has_ind == 0.0
        and n_sym <= 1.0
        and 1.0 <= n_dig <= 2.0
        and length <= 13.0
        and alpha_len >= 4.0
        and llr >= _f32(0.2)
        and dcov < _f32(0.6)
        and _RE_R2.fullmatch(pw) is not None
    ):
        hits.append((
            1, 1, "R2_unseen_name_short_digits",
            "Looks like an unfamiliar name or regional word with a 1-2 digit suffix",
        ))

    if (
        _RE_R3.fullmatch(pw) is not None
        and llr >= _f32(0.5)
        and dcov < _f32(0.85)
        and (_has_camel_split(pw) or has_ind == 1.0)
    ):
        hits.append((
            1, 2, "R3_pure_alpha_name_combo",
            "Pure-letter word combination matching Indic name phonetics without digits or symbols",
        ))

    if (
        _RE_R4.fullmatch(pw) is not None
        and n_dig == 0.0
        and (has_ind == 1.0 or llr >= _f32(0.2))
    ):
        hits.append((
            2, 3, "R4_two_alpha_separator_combo",
            "Two alphabetic name-like tokens joined by a single separator without digits",
        ))

    if (
        has_ind == 0.0
        and leet >= 1.0
        and n_sym <= 1.0
        and n_upp <= 2.0
        and 1.0 <= n_dig <= 4.0
        and length <= 11.0
        and alpha_len >= 3.0
        and llr >= _f32(0.5)
        and dcov < _f32(0.6)
        and _RE_R5.fullmatch(pw) is not None
    ):
        hits.append((
            1, 4, "R5_unseen_short_leet",
            "Short unfamiliar name-like stem with simple leetspeak substitutions",
        ))

    if not hits:
        return 3, [], []

    hits.sort(key=lambda item: (item[0], item[1]))
    cap = hits[0][0]
    ids = [item[2] for item in hits]
    reasons = [{"source": "rule", "text": item[3]} for item in hits]
    return cap, ids, reasons


def apply_hybrid(
    passwords: Sequence[str],
    X: np.ndarray,
    ml_pred: np.ndarray,
) -> tuple[np.ndarray, list[list[str]], list[bool]]:
    """Apply frozen downgrade-only cap rules to ML predictions."""
    hyb = np.asarray(ml_pred, dtype=np.int8).copy()
    hit_ids: list[list[str]] = []
    downgraded: list[bool] = []
    for i, pw in enumerate(passwords):
        cap, ids, _ = evaluate_rules(pw, X[i])
        hit_ids.append(ids)
        if cap < int(hyb[i]):
            hyb[i] = cap
            downgraded.append(True)
        else:
            downgraded.append(False)
    return hyb, hit_ids, downgraded
