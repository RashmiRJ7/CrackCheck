"""Build, oracle-label, leak-filter, and split the CrackCheck dataset (Member 1).

Owner: Member 1
Inputs: data/raw/*, data/lexicon_full.json, shared/lexicon.json
Outputs: data/processed/{train,val,test_general,test_freq_weak}.csv, shared/lexicon.json (common_tokens), data/test_manifest.json
Docs: docs/07-data-and-evaluation.md (Sections 1-4), docs/06-decisions.md (D1-D6, D13, D15), docs/08-contracts.md (Sections 2.1, 5)
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any
from zxcvbn import (
    matching as _zxcvbn_matching,
    scoring as _zxcvbn_scoring,
    time_estimates as _zxcvbn_time,
    zxcvbn,
)

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import features

TIER_ORDER: tuple[str, ...] = ("Weak", "Moderate", "Strong", "Very Strong")
REAL_SOURCES: frozenset[str] = frozenset({"seclists_top1m", "rockyou", "seclists_common_10k"})
SOURCE_PRIORITY: tuple[str, ...] = (
    "seclists_top1m",
    "rockyou",
    "seclists_common_10k",
    "synthetic_strong",
    "synthetic_indic",
)
TOKEN_RE = re.compile(r"[a-z]+")
VALID_COMMON_TOKEN_RE = re.compile(r"^[a-z]{4,}$")

_WORKER_USER_INPUTS: list[str] = []
_WORKER_FULL_TOKENS: set[str] = set()
_WORKER_MAX_FULL_TOK: int = 0
_WORKER_DICT_RANKS: dict[str, Any] = {"ranks": {}, "max_tok": 0}
_WORKER_APPLY_A1_CAPS: bool = True
_DEFAULT_DICT_RANKS_PATH = Path("shared/dict_ranks.json")
_DEFAULT_SANITY_CSV = Path("data/processed/sanity_benchmark.csv")
GIT_BASELINE_COMMIT = "3eedabdecdffb15d3451a5c87d12eb4bcc2f41e3"


def _init_oracle_worker(
    user_inputs: list[str],
    dict_ranks: dict[str, Any] | None = None,
    apply_a1_caps: bool = True,
) -> None:
    global _WORKER_USER_INPUTS, _WORKER_FULL_TOKENS, _WORKER_MAX_FULL_TOK
    global _WORKER_DICT_RANKS, _WORKER_APPLY_A1_CAPS
    _WORKER_USER_INPUTS = [str(arg).lower() for arg in user_inputs]
    _zxcvbn_matching.RANKED_DICTIONARIES["user_inputs"] = _zxcvbn_matching.build_ranked_dict(
        _WORKER_USER_INPUTS
    )
    _WORKER_FULL_TOKENS = {t for t in _WORKER_USER_INPUTS if len(t) >= 4}
    _WORKER_MAX_FULL_TOK = max((len(t) for t in _WORKER_FULL_TOKENS), default=0)
    _WORKER_DICT_RANKS = dict_ranks if dict_ranks is not None else {"ranks": {}, "max_tok": 0}
    _WORKER_APPLY_A1_CAPS = apply_a1_caps


def _is_multiword_passphrase(raw: str) -> bool:
    """D4 guardrail: detect 3+ separator-delimited alphabetic words (e.g. Diceware passphrases)."""
    for sep in (" ", "-", "_", "."):
        if sep in raw:
            norm_s = raw.replace("-", " ").replace("_", " ").replace(".", " ")
            parts = [p for p in norm_s.split(" ") if p]
            alpha_parts = [p for p in parts if len(p) >= 3 and all(features._is_ascii_letter(c) for c in p)]
            if len(alpha_parts) >= 3 and len(parts) >= 3:
                return True
    return False


def _uncovered_bits_with_full_lex(
    raw: str,
    norm: str,
    full_tokens: set[str],
    max_full_tok: int,
    dict_ranks: dict[str, Any],
) -> float:
    """Compute uncovered random brute-force bits outside Indic/dict/year/DOB/repeat/seq/chunk tokens."""
    n = len(raw)
    if n == 0:
        return 0.0
    ranks: dict[str, int] = dict_ranks.get("ranks") or {}
    dict_max = int(dict_ranks.get("max_tok") or 0)
    max_tok = max(dict_max, max_full_tok)
    lower_raw = features._to_ascii_lower(raw)

    covered = [False] * n
    # Mark years, DOB-like digit/separated spans, repeats, chunk repeats, sequences
    i = 0
    while i < n:
        if i + 4 <= n and features._is_year_window(raw, i):
            for k in range(i, i + 4):
                covered[k] = True
        # Repeat runs >= 3 (or >= 2 for digits)
        r_len = 1
        while i + r_len < n and raw[i + r_len] == raw[i]:
            r_len += 1
        if r_len >= 3 or (r_len >= 2 and features._is_ascii_digit(raw[i])):
            for k in range(i, i + r_len):
                covered[k] = True
        # Repeated 2- or 3-char chunks
        for ulen in (2, 3):
            if i + 2 * ulen <= n:
                unit = lower_raw[i : i + ulen]
                pos = i + ulen
                while pos + ulen <= n and lower_raw[pos : pos + ulen] == unit:
                    pos += ulen
                if pos - i >= 2 * ulen:
                    for k in range(i, pos):
                        covered[k] = True
        i += 1

    # Mark monotonic sequences >= 3
    for idx in range(n):
        if idx + 3 <= n:
            a, b = lower_raw[idx], lower_raw[idx + 1]
            same_t = (features._is_ascii_lower(a) and features._is_ascii_lower(b)) or (
                features._is_ascii_digit(a) and features._is_ascii_digit(b)
            )
            step = ord(b) - ord(a)
            if same_t and (step == 1 or step == -1):
                slen = 2
                while idx + slen < n:
                    pa, pb = lower_raw[idx + slen - 1], lower_raw[idx + slen]
                    same2 = (features._is_ascii_lower(pa) and features._is_ascii_lower(pb)) or (
                        features._is_ascii_digit(pa) and features._is_ascii_digit(pb)
                    )
                    if same2 and ord(pb) - ord(pa) == step:
                        slen += 1
                    else:
                        break
                if slen >= 3:
                    for k in range(idx, idx + slen):
                        covered[k] = True

    # Mark DOB spans (6/8 digits or separated DD/MM/YYYY etc.) when has_dob_pattern fires
    if features.compute_has_dob_pattern(raw) == 1:
        for idx in range(n):
            if features._is_ascii_digit(raw[idx]):
                j = idx
                while j < n and (features._is_ascii_digit(raw[j]) or raw[j] in ("/", "-", ".")):
                    j += 1
                digits_in_span = sum(1 for ch in raw[idx:j] if features._is_ascii_digit(ch))
                if digits_in_span in (6, 8):
                    for k in range(idx, j):
                        covered[k] = True

    # Mark Indic full_tokens (len >= 4) and dict_ranks (len >= 3) on norm
    j = 0
    while j < n:
        found = 0
        lim = min(max_tok, n - j)
        for length in range(lim, 2, -1):
            sub = norm[j : j + length]
            if (length >= 4 and sub in full_tokens) or (sub in ranks):
                found = length
                break
        if found > 0:
            for k in range(j, j + found):
                covered[k] = True
            j += found
        else:
            j += 1

    uncov_chars = [raw[k] for k in range(n) if not covered[k]]
    if not uncov_chars:
        return 0.0
    pool_u = features._char_pool_size("".join(uncov_chars))
    return len(uncov_chars) * math.log2(pool_u) if pool_u > 0 else 0.0


def apply_a1_policy_caps(
    password: str,
    base_score: int,
    full_tokens: set[str],
    max_full_tok: int,
    dict_ranks: dict[str, Any],
) -> int:
    """Apply Amendment A1 deterministic weak-pattern policy caps while respecting D4 guardrails."""
    if base_score <= 1:
        return base_score

    raw = features.sanitize_and_cap(password)
    n = len(raw)
    if n == 0:
        return base_score

    # D4 Guardrail 1: genuine multi-word passphrases are never capped
    if _is_multiword_passphrase(raw):
        return base_score

    lower_raw = features._to_ascii_lower(raw)
    norm = features.normalise_leet(raw)

    # D4 Guardrail 2: long high-entropy uncovered suffix (>= 45 bits, e.g., >=9 mixed random chars)
    uncov_bits = _uncovered_bits_with_full_lex(raw, norm, full_tokens, max_full_tok, dict_ranks)
    if uncov_bits >= 45.0:
        return base_score

    n_digit = sum(1 for ch in raw if features._is_ascii_digit(ch))
    n_letter = sum(1 for ch in raw if features._is_ascii_letter(ch))
    n_symbol = n - n_letter - n_digit
    is_alpha_only = n > 0 and n_digit == 0 and n_symbol == 0

    _cov_full, longest_full = features.match_lexicon(norm, full_tokens, max_full_tok)
    dict_rank, dict_cov, _est, _uncov_d = features.compute_dict_and_estimator(
        raw, norm, lower_raw, dict_ranks, {"indic": full_tokens, "common": set(), "indic_max": max_full_tok, "common_max": 0}
    )
    known_stem = (longest_full >= 4) or (dict_cov >= 0.40 and dict_rank <= 4.5)

    _ewy, has_year_any, trailing_digits = features.compute_year_features(raw)
    has_dob = features.compute_has_dob_pattern(raw)
    norm_wps = features.compute_norm_word_plus_suffix(raw)
    max_rep = features.compute_max_repeat_run(raw)
    max_seq = features.compute_longest_sequence_run(lower_raw)
    max_chunk = features.compute_max_chunk_repeat(lower_raw)

    # Leading leeted/alpha stem + single optional separator + digit tail (+ optional 1 trailing symbol after >=2 digits)
    eff_end = n
    trailing_sym_after_digits = False
    eff_trailing_digits = trailing_digits
    if (
        trailing_digits == 0
        and n >= 3
        and not features._is_ascii_letter(raw[n - 1])
        and not features._is_ascii_digit(raw[n - 1])
        and features._is_ascii_digit(raw[n - 2])
    ):
        d_start = n - 1
        while d_start > 0 and features._is_ascii_digit(raw[d_start - 1]):
            d_start -= 1
        if (n - 1) - d_start >= 2:
            eff_end = n - 1
            eff_trailing_digits = (n - 1) - d_start
            trailing_sym_after_digits = True

    tail_start = eff_end - eff_trailing_digits
    stem_part = raw[:tail_start]
    sep_count = 0
    while stem_part and not features._is_ascii_letter(stem_part[-1]) and not features._is_ascii_digit(stem_part[-1]):
        stem_part = stem_part[:-1]
        sep_count += 1
    norm_stem = features.normalise_leet(stem_part)
    has_clean_leeted_stem = (
        len(norm_stem) >= 4
        and sep_count <= 1
        and features._is_ascii_letter(raw[0])
        and all(features._is_ascii_lower(c) for c in norm_stem)
        and (
            norm_stem in full_tokens
            or norm_stem in (dict_ranks.get("ranks") or {})
            or (longest_full >= 4 and longest_full >= len(norm_stem) - 2)
        )
    )

    tail_str = raw[tail_start:eff_end]
    distinct_tail_digits = set(tail_str)
    tail_uniq_ratio = (len(distinct_tail_digits) / eff_trailing_digits) if eff_trailing_digits > 0 else 1.0

    # For Policy Cap 2, ensure the stem itself isn't followed by extra non-separator random characters
    strict_stem_plus_digits = False
    if has_clean_leeted_stem and eff_trailing_digits >= 1:
        strict_stem_plus_digits = True
    elif norm_wps == 1:
        if has_dob == 1 and uncov_bits < 15.0:
            strict_stem_plus_digits = True
        else:
            # Verify at most 2 non-digit chars lie outside matched Indic/dict tokens (e.g. '@', '_')
            strict_stem_plus_digits = (len(stem_part) - max(longest_full, int(round(dict_cov * n)))) <= 2

    cap = base_score
    # Policy Cap 1: Pure-alphabetic single word <= 14 chars -> Weak (score 1)
    if is_alpha_only and n <= 14:
        cap = min(cap, 1)

    # Policy Cap 2: Known INDIC/dict stem + optional separator + year / DOB / short numeric suffix (<= 4 digits)
    # (+ optional single trailing punctuation char directly after >=2 digits, e.g. 'Belagavi2025!', 'Sahyadri123!') -> Weak (1)
    if known_stem and strict_stem_plus_digits and (
        has_year_any == 1
        or has_dob == 1
        or (1 <= trailing_digits <= 4)
        or (trailing_sym_after_digits and 2 <= eff_trailing_digits <= 4)
    ):
        cap = min(cap, 1)

    # Policy Cap 3: Leeted/alpha stem + separator + repeated/chunked/low-diversity digits -> Moderate (2) or Weak (1)
    if has_clean_leeted_stem and trailing_digits >= 3 and (
        tail_uniq_ratio <= 0.5 or max_rep >= 3 or max_chunk >= 4 or max_seq >= 4
    ):
        if n <= 11 or has_year_any == 1 or has_dob == 1 or len(distinct_tail_digits) == 1:
            cap = min(cap, 1)
        else:
            cap = min(cap, 2)

    return cap


def _oracle_label_worker(password: str) -> int:
    pw_for_zxcvbn = password[:72] if len(password) > 72 else password
    matches = _zxcvbn_matching.omnimatch(pw_for_zxcvbn, _zxcvbn_matching.RANKED_DICTIONARIES)
    res = _zxcvbn_scoring.most_guessable_match_sequence(pw_for_zxcvbn, matches)
    base_score = int(_zxcvbn_time.estimate_attack_times(res["guesses"])["score"])
    if _WORKER_APPLY_A1_CAPS:
        return apply_a1_policy_caps(
            password, base_score, _WORKER_FULL_TOKENS, _WORKER_MAX_FULL_TOK, _WORKER_DICT_RANKS
        )
    return base_score


def _score_to_tier(score: int) -> str:
    if score <= 1:
        return "Weak"
    if score == 2:
        return "Moderate"
    if score == 3:
        return "Strong"
    return "Very Strong"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_printable_ascii(pw: str) -> bool:
    return all(0x20 <= ord(ch) <= 0x7E for ch in pw)


def _classify_clean(pw: str) -> str | None:
    if len(pw) == 0:
        return "empty"
    if not _is_printable_ascii(pw):
        return "non_ascii"
    if len(pw) > 128:
        return "over_128"
    return None


def _flatten_lexicon_categories(data: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    categories = data.get("categories")
    if isinstance(categories, dict):
        for vals in categories.values():
            if isinstance(vals, list):
                for tok in vals:
                    if isinstance(tok, str):
                        low = tok.lower()
                        if len(low) >= 4:
                            out.add(low)
    return out


def _read_txt_source(
    path: Path,
    source_name: str,
    seen_passwords: set[str],
    dropped: dict[str, int],
    track_rank: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    clean_rows: list[dict[str, Any]] = []
    rows_read = 0
    with path.open("rb") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            rows_read += 1
            pw = raw_line.rstrip(b"\r\n").decode("latin-1")
            bad_reason = _classify_clean(pw)
            if bad_reason is not None:
                dropped[bad_reason] += 1
                continue
            if pw in seen_passwords:
                dropped["duplicates"] += 1
                continue
            seen_passwords.add(pw)
            rec: dict[str, Any] = {"password": pw, "source": source_name}
            if track_rank:
                rec["rank"] = line_no
            clean_rows.append(rec)
    return clean_rows, rows_read


def _read_csv_source(
    path: Path,
    source_name: str,
    seen_passwords: set[str],
    dropped: dict[str, int],
    subtype_col: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    clean_rows: list[dict[str, Any]] = []
    rows_read = 0
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows_read += 1
            pw = row.get("password") or ""
            bad_reason = _classify_clean(pw)
            if bad_reason is not None:
                dropped[bad_reason] += 1
                continue
            if pw in seen_passwords:
                dropped["duplicates"] += 1
                continue
            seen_passwords.add(pw)
            rec: dict[str, Any] = {"password": pw, "source": source_name}
            if subtype_col is not None:
                rec["subtype"] = row.get(subtype_col) or ""
            clean_rows.append(rec)
    return clean_rows, rows_read


def _sample_proportional_by_subtype(
    pool: list[dict[str, Any]], target_n: int, rng: random.Random
) -> list[dict[str, Any]]:
    if target_n >= len(pool):
        return list(pool)
    if target_n <= 0:
        return []

    by_subtype: dict[str, list[dict[str, Any]]] = {}
    for row in pool:
        by_subtype.setdefault(row.get("subtype", ""), []).append(row)

    total = len(pool)
    subtypes = sorted(by_subtype.keys())
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    allocated = 0
    for st in subtypes:
        exact = (len(by_subtype[st]) * target_n) / total
        q = min(len(by_subtype[st]), int(exact))
        quotas[st] = q
        allocated += q
        remainders.append((exact - q, st))

    remainders.sort(key=lambda x: (-x[0], x[1]))
    while allocated < target_n:
        progressed = False
        for _, st in remainders:
            if allocated >= target_n:
                break
            if quotas[st] < len(by_subtype[st]):
                quotas[st] += 1
                allocated += 1
                progressed = True
        if not progressed:
            break

    sampled: list[dict[str, Any]] = []
    for st in subtypes:
        q = quotas[st]
        if q > 0:
            sampled.extend(rng.sample(by_subtype[st], q))
    return sampled


def _sample_sources(
    pools: dict[str, list[dict[str, Any]]], target_n: int, rng: random.Random
) -> tuple[list[dict[str, Any]], list[str]]:
    scale = target_n / 200000.0
    warnings: list[str] = []
    sampled: list[dict[str, Any]] = []

    # 1. seclists_top1m: 60,000 at n=200k (ALL of ranks 1-20000, then random from 20001+)
    top1m_pool = pools["seclists_top1m"]
    top20k = [r for r in top1m_pool if r["rank"] <= 20000]
    tail = [r for r in top1m_pool if r["rank"] > 20000]
    top1m_target = round(60000 * scale)
    if target_n >= 200000:
        chosen_top20k = list(top20k)
    else:
        top20k_target = min(len(top20k), round(20000 * scale))
        chosen_top20k = rng.sample(top20k, top20k_target)
    tail_target = max(0, top1m_target - len(chosen_top20k))
    if len(tail) < tail_target:
        warnings.append(
            f"seclists_top1m tail has {len(tail)} rows < target {tail_target}; taking all available."
        )
        chosen_tail = list(tail)
    else:
        chosen_tail = rng.sample(tail, tail_target)
    sampled.extend(chosen_top20k)
    sampled.extend(chosen_tail)

    # 2. rockyou: 50,000 at n=200k
    rock_pool = pools["rockyou"]
    rock_target = round(50000 * scale)
    if len(rock_pool) < rock_target:
        warnings.append(
            f"rockyou has {len(rock_pool)} rows < target {rock_target}; taking all available."
        )
        sampled.extend(rock_pool)
    else:
        sampled.extend(rng.sample(rock_pool, rock_target))

    # 3. seclists_common_10k: all rows at n=200k (scaled proportionally for smaller n)
    c10k_pool = pools["seclists_common_10k"]
    c10k_target = len(c10k_pool) if target_n >= 200000 else min(len(c10k_pool), round(len(c10k_pool) * scale))
    if c10k_target == len(c10k_pool):
        sampled.extend(c10k_pool)
    else:
        sampled.extend(rng.sample(c10k_pool, c10k_target))

    # 4. synthetic_strong: 110,000 at n=200k to keep Strong >= 10.5% at ~145k total after A1 caps
    strong_pool = pools["synthetic_strong"]
    strong_target = round(110000 * scale)
    if len(strong_pool) < strong_target:
        warnings.append(
            f"synthetic_strong has {len(strong_pool)} rows < target {strong_target}; taking all available."
        )
        sampled.extend(strong_pool)
    else:
        sampled.extend(_sample_proportional_by_subtype(strong_pool, strong_target, rng))

    # 5. synthetic_indic: all rows at n=200k (scaled proportionally for smaller n)
    indic_pool = pools["synthetic_indic"]
    indic_target = len(indic_pool) if target_n >= 200000 else min(len(indic_pool), round(len(indic_pool) * scale))
    if indic_target == len(indic_pool):
        sampled.extend(indic_pool)
    else:
        sampled.extend(rng.sample(indic_pool, indic_target))

    return sampled, warnings


def _oracle_label_all(
    rows: list[dict[str, Any]],
    user_inputs: list[str],
    workers: int,
    apply_a1_caps: bool = True,
) -> None:
    passwords = [r["password"] for r in rows]
    total = len(passwords)
    if total == 0:
        return

    dict_ranks = (
        features.load_dict_ranks(_DEFAULT_DICT_RANKS_PATH)
        if _DEFAULT_DICT_RANKS_PATH.exists()
        else {"ranks": {}, "max_tok": 0}
    )

    scores: list[int] = []
    t0 = time.perf_counter()
    printed_estimate = False

    if workers <= 1:
        _init_oracle_worker(user_inputs, dict_ranks, apply_a1_caps)
        for idx, pw in enumerate(passwords, start=1):
            scores.append(_oracle_label_worker(pw))
            if not printed_estimate and (idx == 2000 or idx == total):
                elapsed = max(1e-6, time.perf_counter() - t0)
                rate = idx / elapsed
                proj_total = total / rate
                print(
                    f"[Oracle] {idx}/{total} labelled in {elapsed:.2f}s "
                    f"({rate:.1f} pw/s); projected total oracle time: {proj_total:.1f}s ({proj_total/60:.2f} min)"
                )
                printed_estimate = True
    else:
        chunksize = max(50, min(500, total // (workers * 8) or 1))
        with multiprocessing.Pool(
            processes=workers,
            initializer=_init_oracle_worker,
            initargs=(user_inputs, dict_ranks, apply_a1_caps),
        ) as pool:
            for idx, score in enumerate(
                pool.imap(_oracle_label_worker, passwords, chunksize=chunksize), start=1
            ):
                scores.append(score)
                if not printed_estimate and (idx == 2000 or idx == total):
                    elapsed = max(1e-6, time.perf_counter() - t0)
                    rate = idx / elapsed
                    proj_total = total / rate
                    print(
                        f"[Oracle] {idx}/{total} labelled in {elapsed:.2f}s "
                        f"({rate:.1f} pw/s); projected total oracle time: {proj_total:.1f}s ({proj_total/60:.2f} min)"
                    )
                    printed_estimate = True

    for row, score in zip(rows, scores):
        row["score"] = score
        row["tier"] = _score_to_tier(score)


def _balance_tiers(
    rows: list[dict[str, Any]], rng: random.Random
) -> tuple[list[dict[str, Any]], int]:
    by_tier: dict[str, list[dict[str, Any]]] = {t: [] for t in TIER_ORDER}
    for r in rows:
        by_tier[r["tier"]].append(r)

    dropped_count = 0
    # Pass 1: cap any tier above 40% (leaves headroom under 45% after D3 leak filtering)
    while True:
        total = sum(len(by_tier[t]) for t in TIER_ORDER)
        if total == 0:
            break
        over_tiers = [t for t in TIER_ORDER if len(by_tier[t]) > 0.40 * total]
        if not over_tiers:
            break

        over_tiers.sort(key=lambda t: (-len(by_tier[t]), t))
        progressed = False
        for tier in over_tiers:
            tier_rows = by_tier[tier]
            protected = [r for r in tier_rows if r["source"] == "synthetic_indic"]
            removable = [r for r in tier_rows if r["source"] != "synthetic_indic"]
            if not removable:
                continue
            other_total = total - len(tier_rows)
            max_keep_total = int((0.40 * other_total) / 0.60)
            keep_removable = max(0, max_keep_total - len(protected))
            if keep_removable < len(removable):
                kept = protected + rng.sample(removable, keep_removable)
                dropped_count += len(removable) - keep_removable
                by_tier[tier] = kept
                progressed = True
                break
        if not progressed:
            break

    # Pass 2: if any minority tier is below 10.8%, trim the largest removable tier down incrementally
    while True:
        total = sum(len(by_tier[t]) for t in TIER_ORDER)
        if total == 0:
            break
        min_count = min(len(by_tier[t]) for t in TIER_ORDER)
        if min_count >= 0.108 * total:
            break
        # Trim the single largest removable tier in small steps so no tier exceeds 43%
        candidates = sorted(
            [t for t in TIER_ORDER if len(by_tier[t]) > 0.25 * total],
            key=lambda t: (-len(by_tier[t]), t),
        )
        progressed = False
        for tier in candidates:
            tier_rows = by_tier[tier]
            protected = [r for r in tier_rows if r["source"] == "synthetic_indic"]
            removable = [r for r in tier_rows if r["source"] != "synthetic_indic"]
            if not removable:
                continue
            step = max(1, min(2000, len(removable), len(tier_rows) - int(0.25 * total)))
            keep_n = len(removable) - step
            by_tier[tier] = protected + rng.sample(removable, keep_n)
            dropped_count += step
            progressed = True
            break
        if not progressed:
            break

    balanced: list[dict[str, Any]] = []
    for t in TIER_ORDER:
        balanced.extend(by_tier[t])

    final_total = len(balanced)
    if final_total > 0:
        for t in TIER_ORDER:
            cnt = len(by_tier[t])
            pct = (100.0 * cnt) / final_total
            if pct < 10.0:
                print(f"WARNING: tier '{t}' is below 10% after balancing ({cnt}/{final_total} = {pct:.2f}%).")

    return balanced, dropped_count


def _stratified_split(
    rows: list[dict[str, Any]], rng: random.Random
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    by_tier: dict[str, list[dict[str, Any]]] = {t: [] for t in TIER_ORDER}
    for r in rows:
        by_tier[r["tier"]].append(r)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    test_general: list[dict[str, Any]] = []

    for t in TIER_ORDER:
        bucket = list(by_tier[t])
        bucket.sort(key=lambda r: r["password"])
        rng.shuffle(bucket)
        m = len(bucket)
        n_test = round(0.10 * m)
        n_val = round(0.10 * m)
        test_general.extend(bucket[:n_test])
        val.extend(bucket[n_test : n_test + n_val])
        train.extend(bucket[n_test + n_val :])

    return train, val, test_general


def _contains_held_out(norm: str, held_out_set: set[str], min_len: int, max_len: int) -> bool:
    n = len(norm)
    if n < min_len or max_len < min_len:
        return False
    for i in range(n - min_len + 1):
        upper = min(max_len, n - i)
        for length in range(min_len, upper + 1):
            if norm[i : i + length] in held_out_set:
                return True
    return False


def _filter_leakage(
    rows: list[dict[str, Any]], held_out_set: set[str], min_len: int, max_len: int
) -> tuple[list[dict[str, Any]], int]:
    kept: list[dict[str, Any]] = []
    dropped = 0
    for r in rows:
        norm = features.normalise_leet(r["password"])
        if _contains_held_out(norm, held_out_set, min_len, max_len):
            dropped += 1
        else:
            kept.append(r)
    return kept, dropped


def _build_common_tokens(
    train_rows: list[dict[str, Any]], held_out_set: set[str]
) -> tuple[list[str], int, int]:
    real_rows = [r for r in train_rows if r["source"] in REAL_SOURCES]
    df_counter: Counter[str] = Counter()
    for r in real_rows:
        lowered = r["password"].lower()
        doc_tokens = {tok for tok in TOKEN_RE.findall(lowered) if len(tok) >= 4}
        for tok in doc_tokens:
            if tok not in held_out_set:
                df_counter[tok] += 1

    candidates = [(tok, df) for tok, df in df_counter.items() if df >= 3]
    candidates.sort(key=lambda item: (-item[1], item[0]))
    top_tokens = [tok for tok, _ in candidates[:5000]]
    return top_tokens, len(real_rows), len(candidates)


def _sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda r: (r["password"], r["tier"], int(r["score"]), r["source"]))


def _write_split_csv(path: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sorted_rows = _sort_rows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        writer.writerow(["password", "tier", "score", "source"])
        for r in sorted_rows:
            writer.writerow([r["password"], r["tier"], int(r["score"]), r["source"]])
    return sorted_rows


def _tier_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = {t: 0 for t in TIER_ORDER}
    for r in rows:
        counts[r["tier"]] += 1
    return counts


def _run_self_checks(
    splits: dict[str, list[dict[str, Any]]],
    out_dir: Path,
    held_out_set: set[str],
    min_held_len: int,
    max_held_len: int,
    common_tokens: list[str],
    manifest_counts: dict[str, Any],
    dry_run: bool,
    manifest_path: Path,
) -> bool:
    all_ok = True
    print("\n=== SELF-CHECK ===")

    # 1. No password in more than one split
    split_sets = {name: {r["password"] for r in rows} for name, rows in splits.items()}
    names = list(splits.keys())
    overlap_found = False
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = split_sets[names[i]] & split_sets[names[j]]
            if inter:
                overlap_found = True
                print(f"[FAIL] Overlap between {names[i]} and {names[j]}: {len(inter)} passwords")
    if not overlap_found:
        print("[PASS] Disjoint splits: no password appears in more than one split.")
    else:
        all_ok = False

    # 2. Printable ASCII & 1 <= len <= 128
    bad_ascii = 0
    for rows in splits.values():
        for r in rows:
            pw = r["password"]
            if not (1 <= len(pw) <= 128 and _is_printable_ascii(pw)):
                bad_ascii += 1
    if bad_ascii == 0:
        print("[PASS] Character domain: all rows are printable ASCII (0x20-0x7E) with len 1..128.")
    else:
        print(f"[FAIL] Character domain: {bad_ascii} out-of-domain rows found.")
        all_ok = False

    # 3. No held-out token in train or val
    leak_hits = 0
    for split_name in ("train", "val"):
        for r in splits[split_name]:
            norm = features.normalise_leet(r["password"])
            if _contains_held_out(norm, held_out_set, min_held_len, max_held_len):
                leak_hits += 1
    if leak_hits == 0:
        print("[PASS] Leak filter: 0 held-out tokens (len >= 4 after normalise_leet) in train/val.")
    else:
        print(f"[FAIL] Leak filter: {leak_hits} held-out token leaks found in train/val.")
        all_ok = False

    # 4. common_tokens valid & no held-out tokens
    bad_ct = [t for t in common_tokens if (t in held_out_set) or not VALID_COMMON_TOKEN_RE.match(t)]
    if not bad_ct:
        print(f"[PASS] common_tokens: all {len(common_tokens)} tokens match [a-z]{{4,}} and contain 0 held-out tokens.")
    else:
        print(f"[FAIL] common_tokens: {len(bad_ct)} invalid or leaked tokens found.")
        all_ok = False

    # 5. Valid tiers & consistent scores
    bad_tiers = 0
    for rows in splits.values():
        for r in rows:
            if r["tier"] not in TIER_ORDER or _score_to_tier(int(r["score"])) != r["tier"]:
                bad_tiers += 1
    if bad_tiers == 0:
        print("[PASS] Labels: all tiers and scores are valid and mutually consistent.")
    else:
        print(f"[FAIL] Labels: {bad_tiers} invalid tier/score rows.")
        all_ok = False

    # 6. CSV row counts match expected/manifest counts
    disk_counts: dict[str, int] = {}
    for name in ("train", "val", "test_general", "test_freq_weak"):
        csv_file = out_dir / f"{name}.csv"
        with csv_file.open("r", encoding="utf-8", newline="") as fh:
            disk_counts[name] = sum(1 for _ in csv.DictReader(fh))

    expected_counts = manifest_counts
    if not dry_run:
        written_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_counts = written_manifest.get("counts", {})

    mismatches = [
        f"{k}: disk={disk_counts[k]} vs manifest={expected_counts.get(k)}"
        for k in ("train", "val", "test_general", "test_freq_weak")
        if disk_counts[k] != expected_counts.get(k)
    ]
    if not mismatches:
        print("[PASS] File counts: CSV row counts match manifest counts.")
    else:
        print(f"[FAIL] File counts mismatch: {', '.join(mismatches)}")
        all_ok = False

    return all_ok


def _load_sanity_exclusions(seen_passwords: set[str]) -> int:
    """Exclude curated sanity_benchmark.csv passwords from train/val/test splits."""
    if not _DEFAULT_SANITY_CSV.exists():
        return 0
    added = 0
    with _DEFAULT_SANITY_CSV.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            pw = row.get("password")
            if pw and pw not in seen_passwords:
                seen_passwords.add(pw)
                added += 1
    return added


def _load_frozen_test_exclusions(out_dir: Path, seen_passwords: set[str]) -> int:
    """Exclude all existing frozen test CSV passwords when rebuilding train/val only."""
    frozen_names = (
        "test_general.csv",
        "test_freq_weak.csv",
        "test_indic_seen.csv",
        "test_indic_heldout.csv",
        "test_general_v2.csv",
        "test_indic_heldout_v2.csv",
        "test_indic_heldout_v3.csv",
    )
    added = 0
    for name in frozen_names:
        p = out_dir / name
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                pw = row.get("password")
                if pw and pw not in seen_passwords:
                    seen_passwords.add(pw)
                    added += 1
    return added


def _stratified_train_val_split(
    rows: list[dict[str, Any]], rng: random.Random
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows into 90% train / 10% val stratified by tier (for --train-val-only)."""
    by_tier: dict[str, list[dict[str, Any]]] = {t: [] for t in TIER_ORDER}
    for r in rows:
        by_tier[r["tier"]].append(r)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for t in TIER_ORDER:
        bucket = list(by_tier[t])
        bucket.sort(key=lambda r: r["password"])
        rng.shuffle(bucket)
        m = len(bucket)
        n_val = round(0.11 * m)
        val.extend(bucket[:n_val])
        train.extend(bucket[n_val:])
    return train, val


def _generate_seen_indic_pattern_rows(
    seen_tokens: list[str],
    held_out_set: set[str],
    min_held_len: int,
    max_held_len: int,
    seen_passwords: set[str],
    rng: random.Random,
    target_n: int = 10000,
) -> list[dict[str, Any]]:
    """Generate seen-only synthetic Indic pattern rows balanced across Weak/Moderate/Strong/Very Strong."""
    if not seen_tokens or target_n <= 0:
        return []
    inv_leet: dict[str, list[str]] = {}
    for lc, pc in features.LEET_MAP.items():
        inv_leet.setdefault(pc, []).append(lc)
    for k in inv_leet:
        inv_leet[k].sort()

    def _apply_leet(tok: str, min_k: int = 1, max_k: int = 3) -> str:
        elig = [i for i, ch in enumerate(tok) if ch in inv_leet]
        if not elig:
            return tok
        k = min(len(elig), rng.randint(min_k, max_k))
        chosen = set(rng.sample(elig, k))
        out = "".join(rng.choice(inv_leet[ch]) if i in chosen else ch for i, ch in enumerate(tok))
        if rng.random() < 0.5 and "a" <= out[0] <= "z":
            out = out[0].upper() + out[1:]
        return out

    def _pick_sep(stem: str, allow_empty: bool = True) -> str:
        # Avoid creating double symbol boundaries (e.g. '@-') when a leeted stem ends in a symbol.
        if stem and not features._is_ascii_letter(stem[-1]) and not features._is_ascii_digit(stem[-1]):
            return ""
        pool = ("", "@", "_", "!", "#", "-", ".") if allow_empty else ("@", "_", "!", "#", "-", ".")
        return rng.choice(pool)

    seps = ("", "@", "_", "!", "#", "-", ".")
    lower_digits = "abcdefghijklmnopqrstuvwxyz0123456789"
    lower_only = "abcdefghijklmnopqrstuvwxyz"
    digits_only = "0123456789"
    long_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*-_+="
    med_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$_-"
    trail_syms = ("!", ".", "#", "?", "@", "$")
    families = (
        "pure_alpha",
        "word_year",
        "word_dob",
        "word_short_digits",
        "word_leet_weak",
        "word_leet_chunks",
        "word_moderate_digits",
        "word_strong_med_suffix",
        "word_strong_alnum_suffix",
        "word_strong_bridge",
        "word_long_random",
        "multiword_passphrase",
    )
    rows: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = target_n * 25
    while len(rows) < target_n and attempts < max_attempts:
        fam = families[attempts % len(families)]
        attempts += 1
        tok = rng.choice(seen_tokens)
        base = tok[0].upper() + tok[1:] if rng.random() < 0.5 else tok
        sep = _pick_sep(base, allow_empty=True)

        if fam == "pure_alpha":
            r_case = rng.random()
            if 6 <= len(tok) <= 14:
                pw = (tok[0].upper() + tok[1:]) if r_case < 0.45 else (tok if r_case < 0.85 else tok.upper())
            else:
                tok2 = rng.choice(seen_tokens)
                max_len = 18 if rng.random() < 0.35 else 14
                cand = (tok + tok2)[:max_len]
                pw = (cand[0].upper() + cand[1:]) if r_case < 0.5 else cand
        elif fam == "word_year":
            ts = rng.choice(trail_syms) if rng.random() < 0.25 else ""
            pw = f"{base}{sep}{rng.randint(1965, 2026)}{ts}"
        elif fam == "word_short_digits":
            # Balanced lowercase vs Capitalized Indic word + optional sep + 1..4 digits (+ optional single trailing sym)
            dlen = rng.randint(1, 4)
            tail = rng.choice(("12", "123", "1234", "99", "07", "01", "24", "25")) if rng.random() < 0.4 else "".join(rng.choice(digits_only) for _ in range(dlen))
            ts = rng.choice(trail_syms) if (len(tail) >= 2 and rng.random() < 0.25) else ""
            pw = f"{base}{sep}{tail}{ts}"
        elif fam == "word_dob":
            dd = f"{rng.randint(1, 28):02d}"
            mm = f"{rng.randint(1, 12):02d}"
            yyyy = f"{rng.randint(1960, 2022):04d}"
            fmt = rng.random()
            if fmt < 0.45:
                dob = f"{dd}{mm}{yyyy}"
            elif fmt < 0.70:
                dob = f"{yyyy}{mm}{dd}"
            elif fmt < 0.85:
                dob = f"{dd}{mm}{yyyy[2:]}"
            else:
                dsep = rng.choice(("-", "/", "."))
                dob = f"{dd}{dsep}{mm}{dsep}{yyyy}"
            pw = f"{base}{sep}{dob}"
        elif fam == "word_leet_weak":
            # True Weak: leeted seen Indic word + single optional separator + year / DOB / 1-4 digits
            leeted = _apply_leet(tok, 1, 2)
            lsep = _pick_sep(leeted, allow_empty=True)
            tail_kind = rng.random()
            if tail_kind < 0.45:
                ts = rng.choice(trail_syms) if rng.random() < 0.2 else ""
                tail = f"{rng.randint(1970, 2026)}{ts}"
            elif tail_kind < 0.75:
                digits_t = "".join(rng.choice(digits_only) for _ in range(rng.randint(2, 4)))
                ts = rng.choice(trail_syms) if rng.random() < 0.2 else ""
                tail = f"{digits_t}{ts}"
            else:
                dd = f"{rng.randint(1, 28):02d}"
                mm = f"{rng.randint(1, 12):02d}"
                yyyy = f"{rng.randint(1970, 2020):04d}"
                tail = f"{dd}{mm}{yyyy}"
            pw = f"{leeted}{lsep}{tail}"
        elif fam == "word_leet_chunks":
            leeted = _apply_leet(tok, 1, 3)
            lsep = _pick_sep(leeted, allow_empty=False)
            tail_kind = rng.random()
            if tail_kind < 0.35:
                d1, d2, d3 = rng.choice(digits_only), rng.choice(digits_only), rng.choice(digits_only)
                tail = d1 * 4 + (d2 + d3) * 2
            elif tail_kind < 0.70:
                c = "".join(rng.choice(digits_only) for _ in range(rng.randint(2, 3)))
                tail = c * rng.randint(2, 3)
            else:
                d1, d2 = rng.choice(digits_only), rng.choice(digits_only)
                tail = d1 * rng.randint(3, 5) + d2 * rng.randint(2, 4)
            pw = f"{leeted}{lsep}{tail}"
        elif fam == "word_moderate_digits":
            # True Moderate boundary: Indic word + sep + 5-7 non-DOB random digits or short 2-3 char mixed suffix
            msep = rng.choice(("", "@", "_", "!", "#"))
            if rng.random() < 0.55:
                tail = "".join(rng.choice(digits_only) for _ in range(rng.randint(5, 7)))
            else:
                tail = "".join(rng.choice(med_chars) for _ in range(rng.randint(2, 3)))
            pw = f"{base}{msep}{tail}"
        elif fam == "word_strong_med_suffix":
            # True Strong boundary: Indic word + sep + 3-4 mixed random chars (oracle ~10^8-10^10 guesses)
            ssep = rng.choice(("#", "!", "@", "_", "-", ""))
            suf = "".join(rng.choice(med_chars) for _ in range(rng.randint(3, 4)))
            pw = f"{base}{ssep}{suf}"
        elif fam == "word_strong_alnum_suffix":
            # True Strong boundary: Indic word + sep + 4-5 lowercase/alnum random chars
            ssep = rng.choice(("", "@", "_", "-", "#"))
            if rng.random() < 0.5:
                suf = "".join(rng.choice(lower_digits) for _ in range(rng.randint(4, 5)))
            else:
                suf = "".join(rng.choice(lower_only) for _ in range(rng.randint(4, 5)))
            pw = f"{base}{ssep}{suf}"
        elif fam == "word_strong_bridge":
            # Strong bridge: shorter Indic stem + sep + 4-5 mixed random chars
            bsep = rng.choice(("#", "!", "@", "_"))
            suf = "".join(rng.choice(long_chars) for _ in range(rng.randint(3, 5)))
            pw = f"{base[:8]}{bsep}{suf}"
        elif fam == "word_long_random":
            # D4 hard negative (Very Strong): Indic word + >= 9 mixed random chars
            suf = "".join(rng.choice(long_chars) for _ in range(rng.randint(9, 16)))
            pw = f"{base}{sep}{suf}"
        else:
            if rng.random() < 0.35:
                # D4 hard negative: TitleCase multi-word with '@'/'$'/'!'/'#' separator + 1-2 digits
                w1 = rng.choice(seen_tokens).capitalize()
                w2 = rng.choice(seen_tokens).capitalize()
                w3 = rng.choice(seen_tokens).capitalize() if rng.random() < 0.65 else ""
                msep = rng.choice(("@", "$", "!", "#", "_"))
                digs = "".join(rng.choice(digits_only) for _ in range(rng.randint(1, 2)))
                pw = f"{w1}{msep}{w2}{w3}{digs}"
            else:
                # D4 hard negative (Very Strong): 4-5 uncorrelated multi-word passphrase
                words = [rng.choice(seen_tokens) for _ in range(rng.randint(4, 5))]
                psep = rng.choice(("-", "_", " ", "."))
                pw = psep.join(words)

        if _classify_clean(pw) is not None or pw in seen_passwords:
            continue
        if _contains_held_out(features.normalise_leet(pw), held_out_set, min_held_len, max_held_len):
            continue
        seen_passwords.add(pw)
        rows.append({"password": pw, "source": "synthetic_indic"})
    return rows


def run_build(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    raw_dir: Path = args.raw
    out_dir: Path = args.out_dir
    lex_full_path = Path("data/lexicon_full.json")
    shared_lex_path = Path("shared/lexicon.json")
    manifest_path = Path("data/test_manifest.json")

    if not args.dry_run and not args.train_val_only and manifest_path.exists():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_hashes = existing_manifest.get("sha256_hashes")
        if isinstance(existing_hashes, dict) and len(existing_hashes) > 0 and not args.force:
            print(
                "ABORT: data/test_manifest.json already contains non-empty sha256_hashes. "
                "Frozen test sets are never silently regenerated (D6). Pass --force to override.",
                file=sys.stderr,
            )
            return 1

    full_lex_data = json.loads(lex_full_path.read_text(encoding="utf-8"))
    shared_lex_data = json.loads(shared_lex_path.read_text(encoding="utf-8"))

    full_tokens = _flatten_lexicon_categories(full_lex_data)
    seen_tokens = _flatten_lexicon_categories(shared_lex_data)
    held_out_set = {tok for tok in full_tokens if tok not in seen_tokens and len(tok) >= 4}
    min_held_len = min((len(t) for t in held_out_set), default=4)
    max_held_len = max((len(t) for t in held_out_set), default=0)

    dropped = {
        "non_ascii": 0,
        "over_128": 0,
        "empty": 0,
        "duplicates": 0,
        "leak_train": 0,
        "leak_val": 0,
        "tier_balance": 0,
    }
    seen_passwords: set[str] = set()
    sanity_excluded = _load_sanity_exclusions(seen_passwords)
    if sanity_excluded > 0:
        print(f"Excluded {sanity_excluded} sanity_benchmark passwords before reading raw sources.")
    if args.train_val_only:
        frozen_excluded = _load_frozen_test_exclusions(out_dir, seen_passwords)
        print(
            f"[train-val-only] Excluded {frozen_excluded} existing frozen test passwords "
            "before reading raw sources (frozen test CSVs remain untouched)."
        )
    pools: dict[str, list[dict[str, Any]]] = {}
    dataset_sources: list[dict[str, Any]] = []

    raw_specs = [
        ("seclists_top1m", raw_dir / "seclists_top1m.txt", "txt", True, None),
        ("rockyou", raw_dir / "rockyou_sample.txt", "txt", False, None),
        ("seclists_common_10k", raw_dir / "seclists_common_10k.txt", "txt", False, None),
        ("synthetic_strong", raw_dir / "synthetic_strong.csv", "csv", False, "pattern_subtype"),
        ("synthetic_indic", raw_dir / "synthetic_indic_counterexamples.csv", "csv", False, None),
    ]

    for source_name, path, kind, track_rank, subtype_col in raw_specs:
        if kind == "txt":
            rows, rows_read = _read_txt_source(
                path, source_name, seen_passwords, dropped, track_rank=track_rank
            )
        else:
            rows, rows_read = _read_csv_source(
                path, source_name, seen_passwords, dropped, subtype_col=subtype_col
            )
        pools[source_name] = rows
        dataset_sources.append(
            {
                "source": source_name,
                "filename": path.name,
                "sha256": _sha256_file(path),
                "rows_read": rows_read,
                "clean_unique_rows": len(rows),
            }
        )

    rng = random.Random(args.seed)
    # Blend raw synthetic_indic_counterexamples (up to 15,000) with 10,000 pattern-rich seen Indic rows
    raw_indic_pool = pools["synthetic_indic"]
    kept_raw_indic = raw_indic_pool if len(raw_indic_pool) <= 15000 else rng.sample(raw_indic_pool, 15000)
    extra_indic_rows = _generate_seen_indic_pattern_rows(
        seen_tokens=sorted(seen_tokens),
        held_out_set=held_out_set,
        min_held_len=min_held_len,
        max_held_len=max_held_len,
        seen_passwords=seen_passwords,
        rng=rng,
        target_n=16000,
    )
    pools["synthetic_indic"] = kept_raw_indic + extra_indic_rows
    print(
        f"synthetic_indic pool: {len(kept_raw_indic)} raw + {len(extra_indic_rows)} expanded pattern rows "
        f"= {len(pools['synthetic_indic'])} total"
    )

    sampled_rows, sample_warnings = _sample_sources(pools, args.n, rng)
    for w in sample_warnings:
        print(f"WARNING: {w}")

    _oracle_label_all(sampled_rows, sorted(full_tokens), args.workers)

    if args.train_val_only:
        # Leave all 7 frozen test CSVs and their manifest SHA256 hashes completely untouched.
        balanced, bal_dropped = _balance_tiers(sampled_rows, rng)
        dropped["tier_balance"] = bal_dropped
        train_raw, val_raw = _stratified_train_val_split(balanced, rng)
        train_rows, leak_train = _filter_leakage(train_raw, held_out_set, min_held_len, max_held_len)
        val_rows, leak_val = _filter_leakage(val_raw, held_out_set, min_held_len, max_held_len)
        dropped["leak_train"] = leak_train
        dropped["leak_val"] = leak_val

        common_tokens, n_train_real_rows, n_candidates = _build_common_tokens(train_rows, held_out_set)
        if not args.dry_run:
            updated_lex = dict(shared_lex_data)
            updated_meta = dict(updated_lex.get("common_tokens_meta") or {})
            updated_meta["n_train_real_rows"] = n_train_real_rows
            updated_meta["n_candidates"] = n_candidates
            updated_lex["common_tokens"] = common_tokens
            updated_lex["common_tokens_meta"] = updated_meta
            updated_lex["_status"] = f"populated by ml/build_dataset.py --train-val-only (seed={args.seed}, n={args.n})"
            with shared_lex_path.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(updated_lex, indent=2) + "\n")

        train_sorted = _write_split_csv(out_dir / "train.csv", train_rows)
        val_sorted = _write_split_csv(out_dir / "val.csv", val_rows)

        if not args.dry_run and manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            counts = dict(manifest.get("counts") or {})
            counts["train"] = len(train_sorted)
            counts["val"] = len(val_sorted)
            manifest["counts"] = counts
            td = dict(manifest.get("tier_distribution") or {})
            td["train"] = _tier_counts(train_sorted)
            td["val"] = _tier_counts(val_sorted)
            manifest["tier_distribution"] = td
            dm = dict(manifest.get("dropped") or {})
            dm["leak_train"] = leak_train
            dm["leak_val"] = leak_val
            dm["tier_balance"] = bal_dropped
            manifest["dropped"] = dm
            with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(manifest, indent=2) + "\n")

        # Verify zero held-out leaks in train/val and zero overlap with all frozen test CSVs
        leak_hits = 0
        for s_rows in (train_sorted, val_sorted):
            for r in s_rows:
                norm = features.normalise_leet(r["password"])
                if _contains_held_out(norm, held_out_set, min_held_len, max_held_len):
                    leak_hits += 1
        train_set = {r["password"] for r in train_sorted}
        val_set = {r["password"] for r in val_sorted}
        assert train_set.isdisjoint(val_set), "Overlap between rebuilt train and val!"
        assert leak_hits == 0, f"Leak filter failed: {leak_hits} held-out hits in train/val!"
        bad_ct = [t for t in common_tokens if (t in held_out_set) or not VALID_COMMON_TOKEN_RE.match(t)]
        assert not bad_ct, f"Invalid or leaked common_tokens: {bad_ct[:5]}"

        print("\n=== TRAIN/VAL-ONLY SUMMARY ===")
        print(f"seed={args.seed} | n_target={args.n} | bal_dropped={bal_dropped} | leak_train={leak_train} | leak_val={leak_val}")
        for split_name, s_rows in (("train", train_sorted), ("val", val_sorted)):
            tc = _tier_counts(s_rows)
            parts = [
                f"{t}={tc[t]} ({(100.0 * tc[t] / len(s_rows)) if s_rows else 0.0:.1f}%)"
                for t in TIER_ORDER
            ]
            print(f"  {split_name:<6s} (n={len(s_rows)}): " + ", ".join(parts))
            ind_rows = [r for r in s_rows if r["source"] == "synthetic_indic"]
            itc = _tier_counts(ind_rows)
            iparts = [
                f"{t}={itc[t]} ({(100.0 * itc[t] / len(ind_rows)) if ind_rows else 0.0:.1f}%)"
                for t in TIER_ORDER
            ]
            print(f"    synthetic_indic (n={len(ind_rows)}): " + ", ".join(iparts))
        print(f"common_tokens: count={len(common_tokens)} (train_real_rows={n_train_real_rows}, candidates={n_candidates})")
        print(f"Total runtime: {time.perf_counter() - t_start:.2f}s")
        return 0

    # 5. Weak-by-frequency test set (10% of sampled seclists_top1m ranks 1-20000)
    freq_pool = [r for r in sampled_rows if r["source"] == "seclists_top1m" and r["rank"] <= 20000]
    n_freq_test = round(0.10 * len(freq_pool))
    freq_chosen = rng.sample(freq_pool, n_freq_test) if n_freq_test > 0 else []
    freq_pw_set = {r["password"] for r in freq_chosen}
    test_freq_weak = list(freq_chosen)
    remaining = [r for r in sampled_rows if r["password"] not in freq_pw_set]

    # 6. Tier balance (max 45% per tier, never drop synthetic_indic)
    balanced, bal_dropped = _balance_tiers(remaining, rng)
    dropped["tier_balance"] = bal_dropped

    # 7. Stratified split: test_general 10%, val 10%, train 80%
    train_raw, val_raw, test_general = _stratified_split(balanced, rng)

    # 8. Leak filter (D3) on TRAIN and VAL only
    train_rows, leak_train = _filter_leakage(train_raw, held_out_set, min_held_len, max_held_len)
    val_rows, leak_val = _filter_leakage(val_raw, held_out_set, min_held_len, max_held_len)
    dropped["leak_train"] = leak_train
    dropped["leak_val"] = leak_val

    # 9. common_tokens from final real-leak TRAIN rows
    common_tokens, n_train_real_rows, n_candidates = _build_common_tokens(train_rows, held_out_set)
    if not args.dry_run:
        updated_lex = dict(shared_lex_data)
        updated_meta = dict(updated_lex.get("common_tokens_meta") or {})
        updated_meta["n_train_real_rows"] = n_train_real_rows
        updated_meta["n_candidates"] = n_candidates
        updated_lex["common_tokens"] = common_tokens
        updated_lex["common_tokens_meta"] = updated_meta
        updated_lex["_status"] = f"populated by ml/build_dataset.py (seed={args.seed}, n={args.n})"
        with shared_lex_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(updated_lex, indent=2) + "\n")

    # 10. Write CSVs
    splits = {
        "train": _write_split_csv(out_dir / "train.csv", train_rows),
        "val": _write_split_csv(out_dir / "val.csv", val_rows),
        "test_general": _write_split_csv(out_dir / "test_general.csv", test_general),
        "test_freq_weak": _write_split_csv(out_dir / "test_freq_weak.csv", test_freq_weak),
    }

    counts = {
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "test_general": len(splits["test_general"]),
        "test_freq_weak": len(splits["test_freq_weak"]),
        "test_indic_seen": None,
        "test_indic_heldout": None,
    }
    tier_dist = {name: _tier_counts(rows) for name, rows in splits.items()}

    # 11. Manifest (unless --dry-run)
    if not args.dry_run:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        manifest.pop("_note", None)
        manifest["schema_version"] = "2.0"
        manifest["revision"] = "v2-lexicon-expansion"
        manifest["git_baseline_commit"] = GIT_BASELINE_COMMIT
        manifest["dataset_split_seed"] = args.seed
        manifest["lexicon_split_seed"] = shared_lex_data.get("split_seed")
        manifest["dataset_sources"] = dataset_sources
        manifest["counts"] = counts
        manifest["dropped"] = dropped
        manifest["tier_distribution"] = tier_dist
        hashes = dict(manifest.get("sha256_hashes") or {})
        hashes["test_general.csv"] = _sha256_file(out_dir / "test_general.csv")
        hashes["test_freq_weak.csv"] = _sha256_file(out_dir / "test_freq_weak.csv")
        manifest["sha256_hashes"] = hashes
        with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(manifest, indent=2) + "\n")

    # 12. Self-check
    checks_ok = _run_self_checks(
        splits=splits,
        out_dir=out_dir,
        held_out_set=held_out_set,
        min_held_len=min_held_len,
        max_held_len=max_held_len,
        common_tokens=common_tokens,
        manifest_counts=counts,
        dry_run=args.dry_run,
        manifest_path=manifest_path,
    )

    # Summary
    sampled_by_source = Counter(r["source"] for r in sampled_rows)
    print("\n=== SUMMARY ===")
    print(f"Mode: {'DRY-RUN' if args.dry_run else 'FULL'} | n_target={args.n} | seed={args.seed} | workers={args.workers}")
    print("Rows sampled per source:")
    for src in SOURCE_PRIORITY:
        print(f"  {src:<20s}: {sampled_by_source[src]} (clean unique available={len(pools[src])})")
    print("Dropped counts:")
    for k, v in dropped.items():
        print(f"  {k:<15s}: {v}")
    print("Tier counts per split:")
    for split_name in ("train", "val", "test_general", "test_freq_weak"):
        total_split = len(splits[split_name])
        tc = tier_dist[split_name]
        parts = [
            f"{t}={tc[t]} ({(100.0 * tc[t] / total_split) if total_split else 0.0:.1f}%)"
            for t in TIER_ORDER
        ]
        print(f"  {split_name:<15s} (n={total_split}): " + ", ".join(parts))
    print(
        f"common_tokens: count={len(common_tokens)} "
        f"(train_real_rows={n_train_real_rows}, candidates_df>=3={n_candidates})"
    )
    print(f"  first 20: {common_tokens[:20]}")
    elapsed_total = time.perf_counter() - t_start
    print(f"Total runtime: {elapsed_total:.2f}s ({elapsed_total / 60:.2f} min)")

    return 0 if checks_ok else 1


def main() -> None:
    default_workers = max(1, (os.cpu_count() or 2) - 1)
    parser = argparse.ArgumentParser(description="Build, label, leak-filter, and split CrackCheck dataset.")
    parser.add_argument("--n", type=int, default=200000, help="Target total row count (default: 200000).")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed (default: 42).")
    parser.add_argument("--workers", type=int, default=default_workers, help="Multiprocessing workers.")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"), help="Raw input directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"), help="Output CSV directory.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write only into --out-dir; never touch shared/lexicon.json or data/test_manifest.json.",
    )
    parser.add_argument(
        "--train-val-only",
        action="store_true",
        help="Rebuild only train.csv and val.csv while preserving all frozen test CSVs and hashes.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting non-empty sha256_hashes in data/test_manifest.json.",
    )
    args = parser.parse_args()
    raise SystemExit(run_build(args))


if __name__ == "__main__":
    main()
