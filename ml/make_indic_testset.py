"""Generate, oracle-label, verify, and freeze synthetic Indic test sets (seen & held-out).

Owner: Member 1 (implemented by Member 2 for Step B)
Inputs: data/lexicon_full.json, shared/lexicon.json, data/processed/{train,val,test_general,test_freq_weak}.csv, data/test_manifest.json
Outputs: data/processed/test_indic_seen.csv, data/processed/test_indic_heldout.csv, updated data/test_manifest.json
Docs: docs/07-data-and-evaluation.md, docs/09-report-and-qa.md (Section 2), docs/06-decisions.md (D1-D6), docs/08-contracts.md (Section 7)
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import build_dataset, features

CATEGORIES: tuple[str, ...] = (
    "indian_names",
    "indian_cities",
    "kannada_words",
    "hindi_words",
)
PATTERN_FAMILIES: tuple[str, ...] = (
    "word_only_or_cap",
    "word_digits",
    "word_year",
    "word_dob",
    "word_leet",
    "word_leet_patterned_digits",
    "two_token_combo",
    "word_medium_suffix",
    "word_long_random_suffix",
    "multiword_passphrase",
)
SEPARATORS: tuple[str, ...] = ("", "@", "_", "!", "#", "-", ".")
SHORT_DIGIT_SUFFIXES: tuple[str, ...] = (
    "1", "7", "07", "12", "23", "42", "69", "99", "007", "123", "321", "786", "1234", "4321"
)
MEDIUM_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$_-"
LONG_SUFFIX_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*-_+="


def _invert_leet_map() -> dict[str, list[str]]:
    """Build char -> leet replacements from features.LEET_MAP."""
    inv: dict[str, list[str]] = {}
    for leet_ch, plain_ch in features.LEET_MAP.items():
        inv.setdefault(plain_ch, []).append(leet_ch)
    for k in inv:
        inv[k].sort()
    return inv


_INV_LEET_MAP: dict[str, list[str]] = _invert_leet_map()


def _cap_first(word: str) -> str:
    return word[0].upper() + word[1:] if word else word


def _apply_leet(word: str, rng: random.Random, min_subs: int = 1, max_subs: int = 3) -> str:
    """Substitute 1..max_subs characters using features.LEET_MAP inverse."""
    eligible = [i for i, ch in enumerate(word) if ch in _INV_LEET_MAP]
    if not eligible:
        return _cap_first(word)
    k = min(len(eligible), rng.randint(min_subs, max_subs))
    chosen = set(rng.sample(eligible, k))
    chars = [
        rng.choice(_INV_LEET_MAP[ch]) if i in chosen else ch
        for i, ch in enumerate(word)
    ]
    out = "".join(chars)
    if rng.random() < 0.5 and "a" <= out[0] <= "z":
        out = out[0].upper() + out[1:]
    return out


def _random_chars(rng: random.Random, alphabet: str, min_len: int, max_len: int) -> str:
    length = rng.randint(min_len, max_len)
    return "".join(rng.choice(alphabet) for _ in range(length))


def _load_existing_passwords(paths: list[Path]) -> set[str]:
    existing: set[str] = set()
    all_paths = list(paths)
    sanity_p = Path("data/processed/sanity_benchmark.csv")
    if sanity_p.exists() and sanity_p not in all_paths:
        all_paths.append(sanity_p)
    for p in all_paths:
        with p.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                pw = row.get("password")
                if pw is not None:
                    existing.add(pw)
    return existing


def _load_train_val_rows(paths: list[Path]) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for p in paths:
        with p.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                pw = row.get("password")
                if pw is not None:
                    rows.append((p.name, pw))
    return rows


def _generate_candidate_password(
    family: str,
    primary_tok: str,
    secondary_pool: list[str],
    rng: random.Random,
) -> str:
    base = _cap_first(primary_tok) if rng.random() < 0.55 else primary_tok
    sep = rng.choice(SEPARATORS)

    if family == "word_only_or_cap":
        variant = rng.random()
        if variant < 0.45:
            return primary_tok
        if variant < 0.85:
            return _cap_first(primary_tok)
        return primary_tok.upper()

    if family == "word_digits":
        if rng.random() < 0.5:
            suffix = rng.choice(SHORT_DIGIT_SUFFIXES)
        else:
            suffix = "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 4)))
        return f"{base}{sep}{suffix}"

    if family == "word_year":
        year = str(rng.randint(1965, 2026))
        if rng.random() < 0.2:
            year = year + rng.choice(("!", "@", "#", "1"))
        return f"{base}{sep}{year}"

    if family == "word_dob":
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
        return f"{base}{sep}{dob}"

    if family == "word_leet":
        leeted = _apply_leet(primary_tok, rng, min_subs=1, max_subs=3)
        tail_kind = rng.random()
        if tail_kind < 0.35:
            return leeted
        if tail_kind < 0.70:
            return f"{leeted}{sep}{rng.randint(1980, 2025)}"
        return f"{leeted}{sep}{rng.choice(SHORT_DIGIT_SUFFIXES)}"

    if family == "word_leet_patterned_digits":
        leeted = _apply_leet(primary_tok, rng, min_subs=1, max_subs=3)
        psep = sep if sep else rng.choice(("@", "_", "!", "#"))
        tail_kind = rng.random()
        if tail_kind < 0.35:
            d1, d2, d3 = rng.choice("0123456789"), rng.choice("0123456789"), rng.choice("0123456789")
            tail = d1 * 4 + (d2 + d3) * 2
        elif tail_kind < 0.70:
            chunk = "".join(rng.choice("0123456789") for _ in range(rng.randint(2, 3)))
            tail = chunk * rng.randint(2, 3)
        else:
            d1, d2 = rng.choice("0123456789"), rng.choice("0123456789")
            tail = d1 * rng.randint(3, 5) + d2 * rng.randint(2, 4)
        return f"{leeted}{psep}{tail}"

    if family == "two_token_combo":
        other = rng.choice(secondary_pool)
        other_fmt = _cap_first(other) if rng.random() < 0.5 else other
        joiner = rng.choice(("", "_", "@", ".", "-"))
        first, second = (base, other_fmt) if rng.random() < 0.6 else (other_fmt, base)
        tail_kind = rng.random()
        if tail_kind < 0.35:
            return f"{first}{joiner}{second}"
        if tail_kind < 0.70:
            return f"{first}{joiner}{second}{rng.choice(('', '@', '_'))}{rng.randint(10, 999)}"
        return f"{first}{joiner}{second}{rng.choice(('', '@', '!'))}{rng.randint(1985, 2025)}"

    if family == "word_medium_suffix":
        # Designed to populate Moderate / Strong bridge cases
        mid_sep = rng.choice(("_", "-", "@", "!", "#", ""))
        suffix = _random_chars(rng, MEDIUM_CHARS, 5, 9)
        if rng.random() < 0.5:
            return f"{base}{mid_sep}{suffix}"
        return f"{suffix}{mid_sep}{base}"

    if family == "word_long_random_suffix":
        # D4 counter-examples ("Indic word + long random suffix") -> Strong / Very Strong
        long_sep = rng.choice(("_", "-", "@", "!", "#", ""))
        suffix = _random_chars(rng, LONG_SUFFIX_CHARS, 9, 18)
        if rng.random() < 0.7:
            return f"{base}{long_sep}{suffix}"
        return f"{_apply_leet(primary_tok, rng, 1, 2)}{long_sep}{suffix}"

    if family == "multiword_passphrase":
        words = [primary_tok] + [rng.choice(secondary_pool) for _ in range(rng.randint(3, 4))]
        rng.shuffle(words)
        psep = rng.choice(("-", "_", " ", "."))
        return psep.join(words)

    raise ValueError(f"Unknown pattern family: {family}")


def _generate_candidate_pool(
    mode: str,
    tokens_by_cat: dict[str, list[str]],
    all_mode_tokens: list[str],
    held_out_set: set[str],
    min_held_len: int,
    max_held_len: int,
    forbidden: set[str],
    target_pool_size: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Generate unique valid candidates across categories and pattern families."""
    # Give extra weight to medium/long suffix and two-token families so Strong/Very Strong fill easily
    family_cycle: tuple[str, ...] = (
        "word_only_or_cap",
        "word_digits",
        "word_year",
        "word_dob",
        "word_leet",
        "word_leet_patterned_digits",
        "word_leet_patterned_digits",
        "two_token_combo",
        "two_token_combo",
        "two_token_combo",
        "word_medium_suffix",
        "word_medium_suffix",
        "word_medium_suffix",
        "word_medium_suffix",
        "word_long_random_suffix",
        "word_long_random_suffix",
        "word_long_random_suffix",
        "multiword_passphrase",
        "multiword_passphrase",
    )

    non_empty_cats = [c for c in CATEGORIES if tokens_by_cat.get(c)]
    local_seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    source_name = f"synthetic_indic_{mode}"

    attempts = 0
    max_attempts = target_pool_size * 25
    while len(rows) < target_pool_size and attempts < max_attempts:
        cat = non_empty_cats[attempts % len(non_empty_cats)]
        family = family_cycle[(attempts // len(non_empty_cats)) % len(family_cycle)]
        attempts += 1

        primary_tok = rng.choice(tokens_by_cat[cat])
        pw = _generate_candidate_password(family, primary_tok, all_mode_tokens, rng)

        if build_dataset._classify_clean(pw) is not None:
            continue
        if pw in forbidden or pw in local_seen:
            continue

        norm = features.normalise_leet(pw)
        has_held = build_dataset._contains_held_out(norm, held_out_set, min_held_len, max_held_len)
        if mode == "seen" and has_held:
            continue
        if mode == "heldout" and not has_held:
            continue

        local_seen.add(pw)
        rows.append(
            {
                "password": pw,
                "source": source_name,
                "pattern_family": family,
                "is_synthetic": "TRUE",
            }
        )

    return rows


def _select_balanced_rows(
    pool: list[dict[str, Any]],
    target_n: int,
    rng: random.Random,
    set_label: str,
) -> list[dict[str, Any]]:
    """Select target_n rows balanced equally across the 4 tiers and proportionally across pattern families."""
    per_tier_target = target_n // len(build_dataset.TIER_ORDER)
    remainder = target_n % len(build_dataset.TIER_ORDER)

    by_tier: dict[str, list[dict[str, Any]]] = {t: [] for t in build_dataset.TIER_ORDER}
    for r in pool:
        by_tier[r["tier"]].append(r)

    selected: list[dict[str, Any]] = []
    for idx, tier in enumerate(build_dataset.TIER_ORDER):
        want = per_tier_target + (1 if idx < remainder else 0)
        bucket = by_tier[tier]
        if len(bucket) < want:
            raise RuntimeError(
                f"[{set_label}] Tier '{tier}' has only {len(bucket)} candidates < target {want}."
            )
        # Reuse proportional-by-subtype sampler using pattern_family as subtype
        tagged = [{**r, "subtype": r["pattern_family"]} for r in bucket]
        chosen = build_dataset._sample_proportional_by_subtype(tagged, want, rng)
        for r in chosen:
            r.pop("subtype", None)
        selected.extend(chosen)

    return selected


def _write_indic_csv(path: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sorted_rows = sorted(
        rows,
        key=lambda r: (r["password"], r["tier"], int(r["score"]), r["source"], r["pattern_family"]),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        writer.writerow(["password", "tier", "score", "source", "pattern_family", "is_synthetic"])
        for r in sorted_rows:
            writer.writerow(
                [
                    r["password"],
                    r["tier"],
                    int(r["score"]),
                    r["source"],
                    r["pattern_family"],
                    r["is_synthetic"],
                ]
            )
    return sorted_rows


def _run_stage_checks(
    seen_rows: list[dict[str, Any]],
    heldout_rows: list[dict[str, Any]],
    seen_csv: Path,
    heldout_csv: Path,
    target_n: int,
    forbidden_other_splits: set[str],
    train_val_rows: list[tuple[str, str]],
    held_out_set: set[str],
    min_held_len: int,
    max_held_len: int,
) -> bool:
    all_ok = True
    print("\n=== STAGE SELF-CHECK ===")

    seen_pws = [r["password"] for r in seen_rows]
    held_pws = [r["password"] for r in heldout_rows]
    seen_set = set(seen_pws)
    held_set = set(held_pws)

    # 1. Uniqueness within file & target counts
    if len(seen_set) == len(seen_rows) == target_n and len(held_set) == len(heldout_rows) == target_n:
        print(f"[PASS] Row counts & uniqueness: seen={len(seen_rows)}, heldout={len(heldout_rows)} (all unique).")
    else:
        print(
            f"[FAIL] Row counts/uniqueness: seen={len(seen_set)}/{len(seen_rows)} "
            f"heldout={len(held_set)}/{len(heldout_rows)} (target={target_n})."
        )
        all_ok = False

    # 2. Disjointness (seen vs heldout, and both vs train/val/test_general/test_freq_weak)
    cross_overlap = seen_set & held_set
    other_overlap_seen = seen_set & forbidden_other_splits
    other_overlap_held = held_set & forbidden_other_splits
    if not cross_overlap and not other_overlap_seen and not other_overlap_held:
        print("[PASS] Disjointness: zero overlap between seen, held-out, and train/val/test_general/test_freq_weak.")
    else:
        print(
            f"[FAIL] Disjointness: cross={len(cross_overlap)}, "
            f"seen_vs_other={len(other_overlap_seen)}, held_vs_other={len(other_overlap_held)}."
        )
        all_ok = False

    # 3. Character domain
    bad_ascii = 0
    for r in seen_rows + heldout_rows:
        if build_dataset._classify_clean(r["password"]) is not None:
            bad_ascii += 1
    if bad_ascii == 0:
        print("[PASS] Character domain: all rows are printable ASCII (0x20-0x7E) with len 1..128.")
    else:
        print(f"[FAIL] Character domain: {bad_ascii} out-of-domain rows found.")
        all_ok = False

    # 4. Seen-only (zero held-out tokens in test_indic_seen)
    seen_leaks = sum(
        1
        for r in seen_rows
        if build_dataset._contains_held_out(
            features.normalise_leet(r["password"]), held_out_set, min_held_len, max_held_len
        )
    )
    if seen_leaks == 0:
        print("[PASS] Seen-only: 0 held-out tokens in test_indic_seen.")
    else:
        print(f"[FAIL] Seen-only: {seen_leaks} held-out leaks in test_indic_seen.")
        all_ok = False

    # 5. Held-out-contains (every row in test_indic_heldout contains >=1 held-out token)
    missing_held = sum(
        1
        for r in heldout_rows
        if not build_dataset._contains_held_out(
            features.normalise_leet(r["password"]), held_out_set, min_held_len, max_held_len
        )
    )
    if missing_held == 0:
        print("[PASS] Held-out-contains: every row in test_indic_heldout contains >= 1 held-out token.")
    else:
        print(f"[FAIL] Held-out-contains: {missing_held} rows missing a held-out token.")
        all_ok = False

    # 6. Train/val leak rule
    tv_leaks = sum(
        1
        for _, pw in train_val_rows
        if build_dataset._contains_held_out(
            features.normalise_leet(pw), held_out_set, min_held_len, max_held_len
        )
    )
    if tv_leaks == 0:
        print("[PASS] Train/val leak filter: 0 held-out tokens in train.csv and val.csv.")
    else:
        print(f"[FAIL] Train/val leak filter: {tv_leaks} held-out leaks in train/val.")
        all_ok = False

    # 7. Label validity
    bad_labels = 0
    for r in seen_rows + heldout_rows:
        score = int(r["score"])
        if (
            r["tier"] not in build_dataset.TIER_ORDER
            or not (0 <= score <= 4)
            or build_dataset._score_to_tier(score) != r["tier"]
        ):
            bad_labels += 1
    if bad_labels == 0:
        print("[PASS] Labels: all tiers and oracle scores are valid and mutually consistent.")
    else:
        print(f"[FAIL] Labels: {bad_labels} invalid tier/score rows.")
        all_ok = False

    # 8. Staged CSV disk row counts match
    disk_seen = sum(1 for _ in csv.DictReader(seen_csv.open("r", encoding="utf-8", newline="")))
    disk_held = sum(1 for _ in csv.DictReader(heldout_csv.open("r", encoding="utf-8", newline="")))
    if disk_seen == len(seen_rows) and disk_held == len(heldout_rows):
        print(f"[PASS] Staged CSV counts: test_indic_seen={disk_seen}, test_indic_heldout={disk_held}.")
    else:
        print(f"[FAIL] Staged CSV counts mismatch: seen={disk_seen}, heldout={disk_held}.")
        all_ok = False

    return all_ok


def _print_tier_table(name: str, rows: list[dict[str, Any]]) -> None:
    counts = build_dataset._tier_counts(rows)
    total = len(rows)
    print(f"\nTier distribution — {name} (n={total}):")
    for tier in build_dataset.TIER_ORDER:
        cnt = counts[tier]
        pct = (100.0 * cnt / total) if total else 0.0
        print(f"  {tier:<12s}: {cnt:5d} ({pct:5.1f}%)")
    fam_counts = Counter(r["pattern_family"] for r in rows)
    print("  Pattern families:", dict(sorted(fam_counts.items())))


def run_make_indic(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    out_dir: Path = args.out_dir
    stage_dir: Path = args.stage_dir
    full_lex_path = Path("data/lexicon_full.json")
    shared_lex_path = Path("shared/lexicon.json")
    manifest_path = Path("data/test_manifest.json")

    final_seen_path = out_dir / "test_indic_seen.csv"
    final_held_path = out_dir / "test_indic_heldout.csv"

    # Freeze guard: refuse to overwrite frozen Indic test files or non-empty manifest hashes unless --force
    existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing_hashes = existing_manifest.get("sha256_hashes") or {}
    indic_frozen = (
        final_seen_path.exists()
        or final_held_path.exists()
        or bool(existing_hashes.get("test_indic_seen.csv"))
        or bool(existing_hashes.get("test_indic_heldout.csv"))
    )
    if indic_frozen and not args.force:
        print(
            "ABORT: Indic test sets or their sha256_hashes in data/test_manifest.json already exist. "
            "Frozen test sets are never silently overwritten (D6). Pass --force to override.",
            file=sys.stderr,
        )
        return 1

    # Record SHA256 hashes of the 4 existing dataset splits BEFORE doing anything
    protected_names = ("train.csv", "val.csv", "test_general.csv", "test_freq_weak.csv")
    protected_paths = [out_dir / name for name in protected_names]
    before_hashes = {name: build_dataset._sha256_file(out_dir / name) for name in protected_names}

    # Verify the two frozen test sets already match manifest before starting
    for frozen_name in ("test_general.csv", "test_freq_weak.csv"):
        if before_hashes[frozen_name] != existing_hashes.get(frozen_name):
            print(
                f"ABORT: {frozen_name} hash mismatch before start "
                f"(disk={before_hashes[frozen_name]} vs manifest={existing_hashes.get(frozen_name)}).",
                file=sys.stderr,
            )
            return 1

    full_lex_data = json.loads(full_lex_path.read_text(encoding="utf-8"))
    shared_lex_data = json.loads(shared_lex_path.read_text(encoding="utf-8"))

    full_tokens = build_dataset._flatten_lexicon_categories(full_lex_data)
    seen_tokens = build_dataset._flatten_lexicon_categories(shared_lex_data)
    held_out_set = {tok for tok in full_tokens if tok not in seen_tokens and len(tok) >= 4}
    min_held_len = min((len(t) for t in held_out_set), default=4)
    max_held_len = max((len(t) for t in held_out_set), default=0)

    seen_by_cat: dict[str, list[str]] = {}
    held_by_cat: dict[str, list[str]] = {}
    for cat in CATEGORIES:
        full_cat = sorted({str(t).lower() for t in full_lex_data["categories"][cat] if len(str(t)) >= 4})
        seen_cat = sorted({str(t).lower() for t in shared_lex_data["categories"][cat] if len(str(t)) >= 4})
        seen_by_cat[cat] = seen_cat
        held_by_cat[cat] = sorted(tok for tok in full_cat if tok in held_out_set)

    forbidden = _load_existing_passwords(protected_paths)
    train_val_rows = _load_train_val_rows([out_dir / "train.csv", out_dir / "val.csv"])

    rng = random.Random(args.seed)
    pool_size = max(args.n_per_set * 6, 18000)

    seen_candidates = _generate_candidate_pool(
        mode="seen",
        tokens_by_cat=seen_by_cat,
        all_mode_tokens=sorted(seen_tokens),
        held_out_set=held_out_set,
        min_held_len=min_held_len,
        max_held_len=max_held_len,
        forbidden=forbidden,
        target_pool_size=pool_size,
        rng=rng,
    )
    # Ensure disjointness against seen_candidates while generating heldout_candidates
    held_forbidden = forbidden | {r["password"] for r in seen_candidates}
    held_candidates = _generate_candidate_pool(
        mode="heldout",
        tokens_by_cat=held_by_cat,
        all_mode_tokens=sorted(full_tokens),
        held_out_set=held_out_set,
        min_held_len=min_held_len,
        max_held_len=max_held_len,
        forbidden=held_forbidden,
        target_pool_size=pool_size,
        rng=rng,
    )

    oracle_user_inputs = sorted(full_tokens)
    print(f"Labelling {len(seen_candidates)} seen candidates with zxcvbn oracle...")
    build_dataset._oracle_label_all(seen_candidates, oracle_user_inputs, args.workers)
    print(f"Labelling {len(held_candidates)} held-out candidates with zxcvbn oracle...")
    build_dataset._oracle_label_all(held_candidates, oracle_user_inputs, args.workers)

    seen_rows = _select_balanced_rows(seen_candidates, args.n_per_set, rng, "test_indic_seen")
    heldout_rows = _select_balanced_rows(held_candidates, args.n_per_set, rng, "test_indic_heldout")

    stage_seen_path = stage_dir / "test_indic_seen.csv"
    stage_held_path = stage_dir / "test_indic_heldout.csv"
    seen_sorted = _write_indic_csv(stage_seen_path, seen_rows)
    heldout_sorted = _write_indic_csv(stage_held_path, heldout_rows)

    checks_ok = _run_stage_checks(
        seen_rows=seen_sorted,
        heldout_rows=heldout_sorted,
        seen_csv=stage_seen_path,
        heldout_csv=stage_held_path,
        target_n=args.n_per_set,
        forbidden_other_splits=forbidden,
        train_val_rows=train_val_rows,
        held_out_set=held_out_set,
        min_held_len=min_held_len,
        max_held_len=max_held_len,
    )
    if not checks_ok:
        print("ABORT: Stage self-checks failed; leaving outputs in stage dir only.", file=sys.stderr)
        return 1

    # Move staged files into data/processed/ and update data/test_manifest.json
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(stage_seen_path), str(final_seen_path))
    shutil.move(str(stage_held_path), str(final_held_path))
    try:
        stage_dir.rmdir()
        if stage_dir.parent.name == "scratch":
            stage_dir.parent.rmdir()
    except OSError:
        pass

    seen_sha = build_dataset._sha256_file(final_seen_path)
    held_sha = build_dataset._sha256_file(final_held_path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    counts = dict(manifest.get("counts") or {})
    counts["test_indic_seen"] = len(seen_sorted)
    counts["test_indic_heldout"] = len(heldout_sorted)
    manifest["counts"] = counts

    sha256_hashes = dict(manifest.get("sha256_hashes") or {})
    sha256_hashes["test_indic_seen.csv"] = seen_sha
    sha256_hashes["test_indic_heldout.csv"] = held_sha
    manifest["sha256_hashes"] = sha256_hashes

    tier_dist = dict(manifest.get("tier_distribution") or {})
    tier_dist["test_indic_seen"] = build_dataset._tier_counts(seen_sorted)
    tier_dist["test_indic_heldout"] = build_dataset._tier_counts(heldout_sorted)
    manifest["tier_distribution"] = tier_dist

    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(manifest, indent=2) + "\n")

    # Post-move verification
    print("\n=== POST-MOVE VERIFICATION ===")
    after_hashes = {name: build_dataset._sha256_file(out_dir / name) for name in protected_names}
    protected_ok = all(before_hashes[n] == after_hashes[n] for n in protected_names)
    if protected_ok:
        print("[PASS] Protected splits: train, val, test_general, test_freq_weak hashes unchanged.")
    else:
        print("[FAIL] Protected splits hash changed!", file=sys.stderr)
        return 1

    written_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_ok = (
        written_manifest["counts"]["test_indic_seen"] == len(seen_sorted)
        and written_manifest["counts"]["test_indic_heldout"] == len(heldout_sorted)
        and written_manifest["sha256_hashes"]["test_indic_seen.csv"] == seen_sha
        and written_manifest["sha256_hashes"]["test_indic_heldout.csv"] == held_sha
    )
    if manifest_ok:
        print("[PASS] Manifest: counts and SHA256 hashes match data/processed/test_indic_{seen,heldout}.csv.")
    else:
        print("[FAIL] Manifest mismatch after write!", file=sys.stderr)
        return 1

    for name in ("test_general.csv", "test_freq_weak.csv", "test_indic_seen.csv", "test_indic_heldout.csv"):
        print(f"  {name}: disk={build_dataset._sha256_file(out_dir / name)} | manifest={written_manifest['sha256_hashes'][name]}")
    for name in ("train.csv", "val.csv"):
        print(f"  {name}: before={before_hashes[name]} | after={after_hashes[name]}")

    _print_tier_table("test_indic_seen", seen_sorted)
    _print_tier_table("test_indic_heldout", heldout_sorted)

    sample_rng = random.Random(args.seed)
    print("\n15 sample passwords — test_indic_seen:")
    for r in sample_rng.sample(seen_sorted, min(15, len(seen_sorted))):
        print(f"  {r['password']:<34s} | {r['tier']:<11s} | score={r['score']} | {r['pattern_family']}")

    print("\n15 sample passwords — test_indic_heldout:")
    for r in sample_rng.sample(heldout_sorted, min(15, len(heldout_sorted))):
        print(f"  {r['password']:<34s} | {r['tier']:<11s} | score={r['score']} | {r['pattern_family']}")

    elapsed = time.perf_counter() - t_start
    print(f"\nTotal runtime: {elapsed:.2f}s")
    return 0


def main() -> None:
    default_workers = max(1, (os.cpu_count() or 2) - 1)
    parser = argparse.ArgumentParser(description="Generate and freeze synthetic Indic seen & held-out test sets.")
    parser.add_argument("--n-per-set", type=int, default=3000, help="Target rows per test set (default: 3000).")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed (default: 42).")
    parser.add_argument("--workers", type=int, default=default_workers, help="Multiprocessing workers.")
    parser.add_argument("--stage-dir", type=Path, default=Path("scratch/indic_stage"), help="Staging directory.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"), help="Final output directory.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting existing frozen Indic test sets / hashes.",
    )
    args = parser.parse_args()
    raise SystemExit(run_make_indic(args))


if __name__ == "__main__":
    main()
