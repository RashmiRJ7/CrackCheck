"""Implement character-class rule-based baseline and plain Python zxcvbn baseline for comparison.

Owner: Member 3
Inputs: password list / test split | Outputs: baseline tier predictions for evaluation
Docs: docs/07-data-and-evaluation.md, docs/06-decisions.md (D1, D5, D13)
"""

from __future__ import annotations

import multiprocessing
from pathlib import Path
import sys
from typing import Any
from zxcvbn import zxcvbn

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import cache_features, features

TIERS: tuple[str, ...] = cache_features.TIER_ORDER


def score_to_tier_index(score: int) -> int:
    if score <= 1:
        return 0
    if score == 2:
        return 1
    if score == 3:
        return 2
    return 3


def rule_based_predict_one(password: str) -> int:
    """Typical naive character-class password meter baseline (returns tier index 0..3)."""
    raw = features.sanitize_and_cap(password)
    n = len(raw)
    if n < 8:
        return 0
    has_lower = any(features._is_ascii_lower(ch) for ch in raw)
    has_upper = any(features._is_ascii_upper(ch) for ch in raw)
    has_digit = any(features._is_ascii_digit(ch) for ch in raw)
    has_symbol = any(
        not (features._is_ascii_letter(ch) or features._is_ascii_digit(ch)) for ch in raw
    )
    n_classes = int(has_lower) + int(has_upper) + int(has_digit) + int(has_symbol)

    if n >= 12 and n_classes == 4:
        return 3  # Very Strong
    if n >= 10 and n_classes >= 3:
        return 2  # Strong
    if n >= 8 and n_classes >= 2:
        return 1  # Moderate
    return 0      # Weak


def rule_based_predict_batch(passwords: list[str]) -> list[int]:
    return [rule_based_predict_one(pw) for pw in passwords]


def _plain_zxcvbn_worker(pw: str) -> int:
    clipped = pw[:72] if len(pw) > 72 else pw
    res = zxcvbn(clipped)
    return score_to_tier_index(int(res["score"]))


def plain_zxcvbn_predict_batch(passwords: list[str], workers: int = 8) -> list[int]:
    """Plain Python zxcvbn (no Indic user_inputs) baseline, clipped at 72 chars."""
    if workers > 1 and len(passwords) >= 1000:
        with multiprocessing.Pool(processes=workers) as pool:
            return pool.map(_plain_zxcvbn_worker, passwords, chunksize=250)
    return [_plain_zxcvbn_worker(pw) for pw in passwords]
