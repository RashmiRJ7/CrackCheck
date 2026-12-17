"""Verify frozen test-set SHA256 hashes, counts, tiers, and manifest schema match data/test_manifest.json.

Owner: Member 1 & Member 3 (implemented by Member 2 for Day 1 gate)
Inputs: data/test_manifest.json, data/processed/ split CSVs
Outputs: pytest pass/fail
Docs: docs/07-data-and-evaluation.md (Section 4), docs/06-decisions.md (D6), docs/08-contracts.md (Section 7)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
from typing import Any
import pytest

from ml import build_dataset

MANIFEST_PATH = Path("data/test_manifest.json")
PROCESSED_DIR = Path("data/processed")

TEST_CSVS: tuple[str, ...] = (
    "test_general.csv",
    "test_freq_weak.csv",
    "test_indic_seen.csv",
    "test_indic_heldout.csv",
)
TEST_SPLIT_KEYS: tuple[str, ...] = (
    "test_general",
    "test_freq_weak",
    "test_indic_seen",
    "test_indic_heldout",
)
ALL_SPLIT_KEYS: tuple[str, ...] = ("train", "val") + TEST_SPLIT_KEYS
REQUIRED_MANIFEST_KEYS: tuple[str, ...] = (
    "schema_version",
    "dataset_split_seed",
    "lexicon_split_seed",
    "sha256_hashes",
    "dataset_sources",
    "counts",
    "dropped",
    "tier_distribution",
)
REQUIRED_CSV_COLUMNS: set[str] = {"password", "tier", "score", "source"}


def load_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, Any]:
    assert manifest_path.exists(), f"Missing frozen manifest file: {manifest_path}"
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def check_manifest_schema(manifest: dict[str, Any]) -> None:
    """Assert required manifest keys and non-null split/hash entries exist."""
    missing_top = [k for k in REQUIRED_MANIFEST_KEYS if k not in manifest]
    assert not missing_top, f"Manifest missing required top-level key(s): {missing_top}"

    counts = manifest["counts"]
    tier_dist = manifest["tier_distribution"]
    hashes = manifest["sha256_hashes"]

    missing_counts = [k for k in ALL_SPLIT_KEYS if counts.get(k) is None]
    assert not missing_counts, f"Manifest 'counts' missing/null for split(s): {missing_counts}"

    missing_tiers = [k for k in ALL_SPLIT_KEYS if not isinstance(tier_dist.get(k), dict)]
    assert not missing_tiers, (
        f"Manifest 'tier_distribution' missing/invalid for split(s): {missing_tiers}"
    )

    missing_hashes = [f for f in TEST_CSVS if not hashes.get(f)]
    assert not missing_hashes, f"Manifest 'sha256_hashes' missing/empty for file(s): {missing_hashes}"


def check_file_sha256(csv_path: Path, expected_sha256: str) -> None:
    """Assert csv_path exists and matches expected_sha256."""
    assert csv_path.exists(), f"Missing required frozen test file: {csv_path}"
    actual = build_dataset._sha256_file(csv_path)
    assert actual == expected_sha256, (
        f"SHA256 mismatch for {csv_path}: expected {expected_sha256}, got {actual}."
    )


def check_csv_counts_and_tiers(
    csv_path: Path,
    expected_count: int,
    expected_tiers: dict[str, int],
) -> None:
    """Assert CSV row count and tier distribution match manifest values."""
    assert csv_path.exists(), f"Missing CSV file: {csv_path}"
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == expected_count, (
        f"Row count mismatch for {csv_path}: expected {expected_count}, got {len(rows)}."
    )
    actual_tiers = build_dataset._tier_counts(rows)
    assert actual_tiers == expected_tiers, (
        f"Tier distribution mismatch for {csv_path}: expected {expected_tiers}, got {actual_tiers}."
    )


def check_test_csv_validity(csv_path: Path, require_all_weak: bool = False) -> None:
    """Assert test CSV has required columns, valid tiers, unique passwords, and optional all-Weak."""
    assert csv_path.exists(), f"Missing required frozen test file: {csv_path}"
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = set(reader.fieldnames or ())
        missing_cols = sorted(REQUIRED_CSV_COLUMNS - fieldnames)
        assert not missing_cols, f"{csv_path} missing required columns: {missing_cols}"

        seen_passwords: set[str] = set()
        duplicate_count = 0
        non_weak_count = 0
        invalid_tier_count = 0
        for row in reader:
            pw = row["password"]
            if pw in seen_passwords:
                duplicate_count += 1
            seen_passwords.add(pw)

            tier = row["tier"]
            if tier not in build_dataset.TIER_ORDER:
                invalid_tier_count += 1
            if require_all_weak and tier != "Weak":
                non_weak_count += 1

    assert duplicate_count == 0, f"{csv_path} contains {duplicate_count} duplicate password(s)."
    assert invalid_tier_count == 0, f"{csv_path} contains {invalid_tier_count} invalid tier(s)."
    if require_all_weak:
        assert non_weak_count == 0, (
            f"{csv_path} must be 100% Weak, found {non_weak_count} non-Weak row(s)."
        )


# ---------------------------------------------------------------------------
# Pytest gate tests
# ---------------------------------------------------------------------------


def test_manifest_has_required_keys_and_entries() -> None:
    """Manifest must contain all required schema keys and non-null split entries."""
    manifest = load_manifest()
    check_manifest_schema(manifest)


@pytest.mark.parametrize("filename", TEST_CSVS)
def test_frozen_test_file_sha256_matches_manifest(filename: str) -> None:
    """D6: All four frozen test CSVs must exist and match their SHA256 in data/test_manifest.json."""
    manifest = load_manifest()
    expected = manifest["sha256_hashes"].get(filename)
    assert expected, f"Manifest missing sha256_hashes entry for {filename}."
    check_file_sha256(PROCESSED_DIR / filename, expected)


@pytest.mark.parametrize("split_key", TEST_SPLIT_KEYS)
def test_frozen_test_counts_and_tiers_match_manifest(split_key: str) -> None:
    """Row counts and tier distributions of the four frozen test files must match manifest."""
    manifest = load_manifest()
    csv_path = PROCESSED_DIR / f"{split_key}.csv"
    check_csv_counts_and_tiers(
        csv_path,
        int(manifest["counts"][split_key]),
        manifest["tier_distribution"][split_key],
    )


@pytest.mark.parametrize("split_key", ("train", "val"))
def test_train_and_val_counts_and_tiers_match_manifest(split_key: str) -> None:
    """Train/val CSV counts & tiers match manifest when present (skipped if gitignored file absent)."""
    csv_path = PROCESSED_DIR / f"{split_key}.csv"
    if not csv_path.exists():
        pytest.skip(f"{csv_path} not present on this machine (gitignored).")
    manifest = load_manifest()
    check_csv_counts_and_tiers(
        csv_path,
        int(manifest["counts"][split_key]),
        manifest["tier_distribution"][split_key],
    )


def test_frozen_test_columns_uniqueness_and_freq_weak_all_weak() -> None:
    """All four test files have required columns & unique passwords; test_freq_weak is 100% Weak."""
    for filename in TEST_CSVS:
        check_test_csv_validity(
            PROCESSED_DIR / filename,
            require_all_weak=(filename == "test_freq_weak.csv"),
        )


V2_TEST_CSVS: tuple[str, ...] = ("test_general_v2.csv", "test_indic_heldout_v2.csv", "test_indic_heldout_v3.csv")
V2_SPLIT_KEYS: tuple[str, ...] = ("test_general_v2", "test_indic_heldout_v2", "test_indic_heldout_v3")


@pytest.mark.parametrize("filename", V2_TEST_CSVS)
def test_v2_frozen_test_file_sha256_matches_manifest(filename: str) -> None:
    """Phase 0: Frozen v2 test CSVs must exist and match their SHA256 in data/test_manifest.json."""
    manifest = load_manifest()
    expected = manifest["sha256_hashes"].get(filename)
    assert expected, f"Manifest missing sha256_hashes entry for {filename}."
    check_file_sha256(PROCESSED_DIR / filename, expected)


@pytest.mark.parametrize("split_key", V2_SPLIT_KEYS)
def test_v2_frozen_test_counts_and_tiers_match_manifest(split_key: str) -> None:
    """Phase 0: Row counts, tier distributions, columns & uniqueness of v2 test files match manifest."""
    manifest = load_manifest()
    csv_path = PROCESSED_DIR / f"{split_key}.csv"
    assert manifest["counts"].get(split_key) is not None, f"Manifest missing count for {split_key}."
    assert isinstance(manifest["tier_distribution"].get(split_key), dict), (
        f"Manifest missing tier_distribution for {split_key}."
    )
    check_csv_counts_and_tiers(
        csv_path,
        int(manifest["counts"][split_key]),
        manifest["tier_distribution"][split_key],
    )
    check_test_csv_validity(csv_path, require_all_weak=False)


# ---------------------------------------------------------------------------
# Negative test (tmp_path copy only — prove hash mismatch fails)
# ---------------------------------------------------------------------------


def test_negative_detects_modified_byte_in_test_file_copy(tmp_path: Path) -> None:
    manifest = load_manifest()
    src = PROCESSED_DIR / "test_freq_weak.csv"
    expected_sha = manifest["sha256_hashes"]["test_freq_weak.csv"]
    copy_path = tmp_path / "test_freq_weak.csv"
    shutil.copy2(src, copy_path)

    raw = bytearray(copy_path.read_bytes())
    raw[-1] = ord("X") if raw[-1] != ord("X") else ord("Y")
    copy_path.write_bytes(bytes(raw))

    with pytest.raises(AssertionError, match="SHA256 mismatch"):
        check_file_sha256(copy_path, expected_sha)
