"""Verify zero held-out Indic tokens appear in shared/, feature code, extension, or train/val/seen splits.

Owner: Member 1 (implemented by Member 2 for Day 1 gate)
Inputs: data/lexicon_full.json, shared/lexicon.json, shared/rules.json, data/processed/, ml/features.py, extension/
Outputs: pytest pass/fail
Docs: docs/07-data-and-evaluation.md (Section 3), docs/06-decisions.md (D2, D3, D6), docs/08-contracts.md (Section 5)
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import pytest

from ml import build_dataset, features

FULL_LEXICON_PATH = Path("data/lexicon_full.json")
SHARED_LEXICON_PATH = Path("shared/lexicon.json")
SHARED_DICT_RANKS_PATH = Path("shared/dict_ranks.json")
SHARED_INDIC_TRIGRAMS_PATH = Path("shared/indic_trigrams.json")
RULES_PATH = Path("shared/rules.json")
PROCESSED_DIR = Path("data/processed")
EXT_SYNCED_LEXICON_PATH = Path("extension/data/lexicon.json")

REQUIRED_TEST_CSVS: tuple[str, ...] = (
    "test_general.csv",
    "test_freq_weak.csv",
    "test_indic_seen.csv",
    "test_indic_heldout.csv",
)
OPTIONAL_TRAIN_VAL_CSVS: tuple[str, ...] = ("train.csv", "val.csv")
ALL_SIX_CSVS: tuple[str, ...] = OPTIONAL_TRAIN_VAL_CSVS + REQUIRED_TEST_CSVS


def load_held_out_tokens(
    full_lex_path: Path = FULL_LEXICON_PATH,
    shared_lex_path: Path = SHARED_LEXICON_PATH,
) -> tuple[set[str], int, int]:
    """Compute the 30% held-out token set using the exact build_dataset definition."""
    full_data = json.loads(full_lex_path.read_text(encoding="utf-8"))
    seen_data = json.loads(shared_lex_path.read_text(encoding="utf-8"))
    full_tokens = build_dataset._flatten_lexicon_categories(full_data)
    seen_tokens = build_dataset._flatten_lexicon_categories(seen_data)
    held_out = {tok for tok in full_tokens if tok not in seen_tokens and len(tok) >= 4}
    min_len = min((len(t) for t in held_out), default=4)
    max_len = max((len(t) for t in held_out), default=0)
    return held_out, min_len, max_len


def _read_passwords(csv_path: Path) -> list[str]:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        return [row["password"] for row in csv.DictReader(fh)]


def check_csv_no_held_out(
    csv_path: Path,
    held_out_set: set[str],
    min_len: int,
    max_len: int,
) -> None:
    """Assert zero rows in csv_path contain a held-out token (len >= 4 after normalise_leet)."""
    assert csv_path.exists(), f"Missing required CSV file: {csv_path}"
    leak_count = 0
    for pw in _read_passwords(csv_path):
        norm = features.normalise_leet(pw)
        if build_dataset._contains_held_out(norm, held_out_set, min_len, max_len):
            leak_count += 1
    assert leak_count == 0, (
        f"Leakage detected in {csv_path}: {leak_count} row(s) contain a held-out Indic token "
        f"(len >= 4 after normalise_leet)."
    )


def check_csv_every_row_has_held_out(
    csv_path: Path,
    held_out_set: set[str],
    min_len: int,
    max_len: int,
) -> None:
    """Assert every row in csv_path contains at least one held-out token."""
    assert csv_path.exists(), f"Missing required CSV file: {csv_path}"
    total = 0
    missing_count = 0
    for pw in _read_passwords(csv_path):
        total += 1
        norm = features.normalise_leet(pw)
        if not build_dataset._contains_held_out(norm, held_out_set, min_len, max_len):
            missing_count += 1
    assert total > 0, f"Held-out CSV {csv_path} is empty."
    assert missing_count == 0, (
        f"Invalid held-out test set {csv_path}: {missing_count}/{total} row(s) do not contain "
        f"any held-out Indic token."
    )


def check_lexicon_no_held_out(
    lex_path: Path,
    held_out_set: set[str],
) -> None:
    """Assert lexicon categories and common_tokens have zero held-out tokens and valid format."""
    assert lex_path.exists(), f"Missing lexicon file: {lex_path}"
    data = json.loads(lex_path.read_text(encoding="utf-8"))

    seen_cat_tokens = build_dataset._flatten_lexicon_categories(data)
    cat_leaks = sorted(seen_cat_tokens & held_out_set)
    assert not cat_leaks, (
        f"Held-out token leakage in {lex_path} categories: {len(cat_leaks)} leaked token(s) "
        f"(first: {cat_leaks[:5]})."
    )

    common_tokens = data.get("common_tokens")
    assert isinstance(common_tokens, list), f"{lex_path} 'common_tokens' must be a JSON list."

    bad_format = [
        tok
        for tok in common_tokens
        if not isinstance(tok, str) or not build_dataset.VALID_COMMON_TOKEN_RE.match(tok)
    ]
    assert not bad_format, (
        f"Invalid common_tokens format in {lex_path}: {len(bad_format)} token(s) do not match "
        f"[a-z]{{4,}} (first: {bad_format[:5]})."
    )

    common_leaks = sorted(set(common_tokens) & held_out_set)
    assert not common_leaks, (
        f"Held-out token leakage in {lex_path} common_tokens: {len(common_leaks)} leaked token(s) "
        f"(first: {common_leaks[:5]})."
    )


def check_splits_pairwise_disjoint(csv_paths: list[Path]) -> None:
    """Assert no password string appears in more than one CSV split."""
    sets_by_name: list[tuple[str, set[str]]] = []
    for p in csv_paths:
        assert p.exists(), f"Missing CSV for disjointness check: {p}"
        sets_by_name.append((p.name, set(_read_passwords(p))))

    for i in range(len(sets_by_name)):
        name_a, set_a = sets_by_name[i]
        for j in range(i + 1, len(sets_by_name)):
            name_b, set_b = sets_by_name[j]
            overlap = set_a & set_b
            assert not overlap, (
                f"Split overlap between {name_a} and {name_b}: {len(overlap)} shared password(s)."
            )


def check_rules_no_held_out(
    rules_path: Path,
    held_out_set: set[str],
    min_len: int,
    max_len: int,
) -> None:
    """Scan non-stub shared/rules.json for any held-out Indic token."""
    assert rules_path.exists(), f"Missing rules file: {rules_path}"
    data = json.loads(rules_path.read_text(encoding="utf-8"))
    rules = data.get("rules")
    schema_ver = str(data.get("schema_version") or "")
    status = str(data.get("_status") or "")
    if (not rules) and ("placeholder" in schema_ver.lower() or "placeholder" in status.lower()):
        pytest.skip("shared/rules.json is still an empty placeholder stub (pending Member 3).")

    # Recursively scan any literal strings in rule definitions
    leaked_fields: list[str] = []

    def _scan(obj: object, path_key: str) -> None:
        if isinstance(obj, str):
            norm = features.normalise_leet(obj)
            if build_dataset._contains_held_out(norm, held_out_set, min_len, max_len):
                leaked_fields.append(path_key)
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _scan(item, f"{path_key}[{idx}]")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("description", "_status", "_note"):
                    continue
                _scan(v, f"{path_key}.{k}")

    _scan(rules, "rules")
    assert not leaked_fields, (
        f"Held-out token leakage in {rules_path}: matched at {leaked_fields[:5]}."
    )


def check_code_no_held_out(code_path: Path, held_out_set: set[str]) -> None:
    """Assert source file never references lexicon_full or embeds held-out tokens."""
    assert code_path.exists(), f"Missing code file: {code_path}"
    source = code_path.read_text(encoding="utf-8")
    assert "lexicon_full" not in source, (
        f"Forbidden reference to 'lexicon_full' found in {code_path}."
    )
    words = set(re.findall(r"[a-z]{4,}", source.lower()))
    hits = sorted(words & held_out_set)
    assert not hits, (
        f"Held-out token(s) found in {code_path}: {hits[:5]}."
    )


# ---------------------------------------------------------------------------
# Pytest gate tests
# ---------------------------------------------------------------------------


def test_train_and_val_no_held_out_leakage() -> None:
    """D3 leak filter: train.csv and val.csv must contain zero held-out tokens."""
    held_out, min_len, max_len = load_held_out_tokens()
    for name in OPTIONAL_TRAIN_VAL_CSVS:
        p = PROCESSED_DIR / name
        if not p.exists():
            pytest.skip(f"{p} not present on this machine (gitignored).")
        check_csv_no_held_out(p, held_out, min_len, max_len)


def test_shared_lexicon_no_held_out_and_valid_common_tokens() -> None:
    """D2 & contracts: shared/lexicon.json categories & common_tokens have 0 held-out tokens."""
    held_out, _, _ = load_held_out_tokens()
    check_lexicon_no_held_out(SHARED_LEXICON_PATH, held_out)


def test_indic_seen_and_heldout_split_purity() -> None:
    """D5: test_indic_seen has 0 held-out tokens; every row of test_indic_heldout has >= 1."""
    held_out, min_len, max_len = load_held_out_tokens()
    check_csv_no_held_out(PROCESSED_DIR / "test_indic_seen.csv", held_out, min_len, max_len)
    check_csv_every_row_has_held_out(
        PROCESSED_DIR / "test_indic_heldout.csv", held_out, min_len, max_len
    )


def test_all_six_splits_pairwise_disjoint() -> None:
    """All available splits (all 4 test sets + train/val if present) must be pairwise disjoint."""
    for name in REQUIRED_TEST_CSVS:
        p = PROCESSED_DIR / name
        assert p.exists(), f"Missing required frozen test file: {p}"
    paths = [PROCESSED_DIR / name for name in ALL_SIX_CSVS if (PROCESSED_DIR / name).exists()]
    check_splits_pairwise_disjoint(paths)


def test_v2_frozen_sets_disjoint_and_heldout_purity() -> None:
    """Phase 0 & 4: v2/v3 test sets are disjoint from all existing CSVs and heldout files have >=1 held-out token/row."""
    v2_files = ("test_general_v2.csv", "test_indic_heldout_v2.csv", "test_indic_heldout_v3.csv")
    for name in v2_files:
        p = PROCESSED_DIR / name
        assert p.exists(), f"Missing required frozen v2/v3 test file: {p}"
    held_out, min_len, max_len = load_held_out_tokens()
    for ho_name in ("test_indic_heldout_v2.csv", "test_indic_heldout_v3.csv"):
        check_csv_every_row_has_held_out(
            PROCESSED_DIR / ho_name, held_out, min_len, max_len
        )
    paths = [
        PROCESSED_DIR / name
        for name in (ALL_SIX_CSVS + v2_files)
        if (PROCESSED_DIR / name).exists()
    ]
    check_splits_pairwise_disjoint(paths)


def test_rules_json_no_held_out() -> None:
    """D2/D10: shared/rules.json must not contain held-out Indic tokens once populated."""
    held_out, min_len, max_len = load_held_out_tokens()
    check_rules_no_held_out(RULES_PATH, held_out, min_len, max_len)


def test_feature_code_no_held_out_or_lexicon_full() -> None:
    """D2: ml/features.py and extension/lib/features.js must not reference lexicon_full or held-out tokens."""
    held_out, _, _ = load_held_out_tokens()
    check_code_no_held_out(Path("ml/features.py"), held_out)
    check_code_no_held_out(Path("extension/lib/features.js"), held_out)


def test_extension_synced_lexicon_no_held_out() -> None:
    """Extension runtime lexicon (extension/data/lexicon.json) must have 0 held-out tokens when synced."""
    if not EXT_SYNCED_LEXICON_PATH.exists():
        pytest.skip(
            "extension/data/lexicon.json not synced yet (run extension/sync_shared.js to populate)."
        )
    held_out, _, _ = load_held_out_tokens()
    check_lexicon_no_held_out(EXT_SYNCED_LEXICON_PATH, held_out)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def test_shared_dict_ranks_no_held_out_and_valid_hashes() -> None:
    """shared/dict_ranks.json must have 0 entries matching/containing held-out tokens and valid source hashes."""
    assert SHARED_DICT_RANKS_PATH.exists(), f"Missing {SHARED_DICT_RANKS_PATH}"
    data = json.loads(SHARED_DICT_RANKS_PATH.read_text(encoding="utf-8"))
    held_out, min_len, max_len = load_held_out_tokens()
    ranks = data.get("ranks")
    assert isinstance(ranks, dict) and len(ranks) > 10000

    leaked = []
    for tok in ranks:
        if tok in held_out or build_dataset._contains_held_out(features.normalise_leet(tok), held_out, min_len, max_len):
            leaked.append(tok)
    assert not leaked, f"Held-out token substring/exact leakage in dict_ranks.json: {leaked[:10]}"

    src_hashes = data.get("source_hashes") or {}
    for rel_path in ("data/lexicon_full.json", "shared/lexicon.json", "ml/features.py"):
        p = Path(rel_path)
        if p.exists():
            assert src_hashes.get(rel_path) == _file_sha256(p), (
                f"dict_ranks.json source_hashes mismatch for {rel_path}"
            )


def test_shared_indic_trigrams_no_held_out_and_valid_hashes() -> None:
    """shared/indic_trigrams.json must verify 0 held-out leakage and matching source hashes."""
    assert SHARED_INDIC_TRIGRAMS_PATH.exists(), f"Missing {SHARED_INDIC_TRIGRAMS_PATH}"
    data = json.loads(SHARED_INDIC_TRIGRAMS_PATH.read_text(encoding="utf-8"))
    check = data.get("held_out_check") or {}
    assert check.get("passed") is True
    assert check.get("indic_held_out_hits") == 0
    assert check.get("bg_held_out_hits") == 0

    llr = data.get("llr")
    assert isinstance(llr, dict) and len(llr) > 100

    src_hashes = data.get("source_hashes") or {}
    for rel_path in ("data/processed/train.csv", "shared/lexicon.json", "ml/features.py"):
        p = Path(rel_path)
        if p.exists():
            assert src_hashes.get(rel_path) == _file_sha256(p), (
                f"indic_trigrams.json source_hashes mismatch for {rel_path}"
            )


# ---------------------------------------------------------------------------
# Negative tests (tmp_path copies only — prove the checks can fail)
# ---------------------------------------------------------------------------


def test_negative_detects_held_out_in_train_copy(tmp_path: Path) -> None:
    held_out, min_len, max_len = load_held_out_tokens()
    sample_held = sorted(held_out)[0]
    train_copy = tmp_path / "train.csv"
    train_copy.write_text(
        f"password,tier,score,source\n{sample_held}123,Weak,1,rockyou\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="Leakage detected"):
        check_csv_no_held_out(train_copy, held_out, min_len, max_len)


def test_negative_detects_held_out_in_common_tokens_copy(tmp_path: Path) -> None:
    held_out, _, _ = load_held_out_tokens()
    sample_held = sorted(held_out)[0]
    lex_copy = tmp_path / "lexicon.json"
    lex_data = json.loads(SHARED_LEXICON_PATH.read_text(encoding="utf-8"))
    lex_data["common_tokens"] = list(lex_data["common_tokens"]) + [sample_held]
    lex_copy.write_text(json.dumps(lex_data), encoding="utf-8")
    with pytest.raises(AssertionError, match="Held-out token leakage"):
        check_lexicon_no_held_out(lex_copy, held_out)


def test_negative_detects_held_out_in_indic_seen_copy(tmp_path: Path) -> None:
    held_out, min_len, max_len = load_held_out_tokens()
    sample_held = sorted(held_out)[0]
    seen_copy = tmp_path / "test_indic_seen.csv"
    seen_copy.write_text(
        f"password,tier,score,source\n{sample_held}@2005,Weak,1,synthetic_indic_seen\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="Leakage detected"):
        check_csv_no_held_out(seen_copy, held_out, min_len, max_len)
