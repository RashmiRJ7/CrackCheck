"""Generate and freeze fresh Indic held-out v2 test set (seed 4242, 3,000 rows, 750/tier).

Owner: Member 2 (Phase 0b)
Inputs: data/lexicon_full.json, shared/lexicon.json, all existing processed CSVs
Outputs: data/processed/test_indic_heldout_v2.csv, updated data/test_manifest.json
"""

from __future__ import annotations

import argparse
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

from ml import build_dataset, features, make_indic_testset

PROTECTED_CSVS: tuple[str, ...] = (
    "train.csv",
    "val.csv",
    "test_general.csv",
    "test_freq_weak.csv",
    "test_indic_seen.csv",
    "test_indic_heldout.csv",
    "test_general_v2.csv",
)


def run_build_indic_v2(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    out_dir: Path = args.out_dir
    stage_dir: Path = args.stage_dir
    manifest_path = Path("data/test_manifest.json")
    final_path = out_dir / "test_indic_heldout_v2.csv"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing_hashes = manifest.get("sha256_hashes") or {}
    if (final_path.exists() or bool(existing_hashes.get("test_indic_heldout_v2.csv"))) and not args.force:
        print(
            "ABORT: test_indic_heldout_v2.csv or its manifest hash already exists. Pass --force to override.",
            file=sys.stderr,
        )
        return 1

    present_protected = [out_dir / n for n in PROTECTED_CSVS if (out_dir / n).exists()]
    before_hashes = {p.name: build_dataset._sha256_file(p) for p in present_protected}
    forbidden = make_indic_testset._load_existing_passwords(present_protected)

    full_lex_data = json.loads(Path("data/lexicon_full.json").read_text(encoding="utf-8"))
    shared_lex_data = json.loads(Path("shared/lexicon.json").read_text(encoding="utf-8"))
    full_tokens = build_dataset._flatten_lexicon_categories(full_lex_data)
    seen_tokens = build_dataset._flatten_lexicon_categories(shared_lex_data)
    held_out_set = {tok for tok in full_tokens if tok not in seen_tokens and len(tok) >= 4}
    min_held_len = min((len(t) for t in held_out_set), default=4)
    max_held_len = max((len(t) for t in held_out_set), default=0)

    held_by_cat: dict[str, list[str]] = {}
    for cat in make_indic_testset.CATEGORIES:
        full_cat = sorted({str(t).lower() for t in full_lex_data["categories"][cat] if len(str(t)) >= 4})
        held_by_cat[cat] = sorted(tok for tok in full_cat if tok in held_out_set)

    rng = random.Random(args.seed)
    pool_size = max(args.n * 4, 12000)
    candidates = make_indic_testset._generate_candidate_pool(
        mode="heldout",
        tokens_by_cat=held_by_cat,
        all_mode_tokens=sorted(full_tokens),
        held_out_set=held_out_set,
        min_held_len=min_held_len,
        max_held_len=max_held_len,
        forbidden=forbidden,
        target_pool_size=pool_size,
        rng=rng,
    )
    for row in candidates:
        row["source"] = "synthetic_indic_heldout_v2"

    print(f"Labelling {len(candidates)} held-out v2 candidates with zxcvbn oracle...")
    build_dataset._oracle_label_all(candidates, sorted(full_tokens), args.workers)

    selected = make_indic_testset._select_balanced_rows(candidates, args.n, rng, "test_indic_heldout_v2")
    stage_path = stage_dir / "test_indic_heldout_v2.csv"
    sorted_rows = make_indic_testset._write_indic_csv(stage_path, selected)

    # Stage self-checks
    print("\n=== STAGE SELF-CHECK (test_indic_heldout_v2) ===")
    ok = True
    pws = [r["password"] for r in sorted_rows]
    pw_set = set(pws)
    if len(pw_set) == len(sorted_rows) == args.n:
        print(f"[PASS] Unique rows & count: {len(sorted_rows)} unique passwords.")
    else:
        print(f"[FAIL] Count/uniqueness mismatch: {len(pw_set)}/{len(sorted_rows)} vs {args.n}.")
        ok = False

    bad_ascii = sum(1 for pw in pws if build_dataset._classify_clean(pw) is not None)
    if bad_ascii == 0:
        print("[PASS] Character domain: all rows are printable ASCII (0x20-0x7E) with len 1..128.")
    else:
        print(f"[FAIL] Character domain: {bad_ascii} out-of-domain rows.")
        ok = False

    overlap = pw_set & forbidden
    if not overlap:
        print("[PASS] Disjointness: 0 overlap with all 6 v1 CSVs and test_general_v2.")
    else:
        print(f"[FAIL] Disjointness: {len(overlap)} overlapping passwords.")
        ok = False

    missing_held = sum(
        1
        for pw in pws
        if not build_dataset._contains_held_out(
            features.normalise_leet(pw), held_out_set, min_held_len, max_held_len
        )
    )
    if missing_held == 0:
        print("[PASS] Held-out-contains: every row contains >= 1 held-out token.")
    else:
        print(f"[FAIL] Held-out-contains: {missing_held} rows missing held-out token.")
        ok = False

    bad_labels = sum(
        1
        for r in sorted_rows
        if r["tier"] not in build_dataset.TIER_ORDER
        or build_dataset._score_to_tier(int(r["score"])) != r["tier"]
    )
    if bad_labels == 0:
        print("[PASS] Labels: all tiers and oracle scores are valid and mutually consistent.")
    else:
        print(f"[FAIL] Labels: {bad_labels} invalid tier/score rows.")
        ok = False

    if not ok:
        print("ABORT: Stage checks failed; keeping output in stage dir only.", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(stage_path), str(final_path))
    try:
        stage_dir.rmdir()
        if stage_dir.parent.name == "scratch":
            stage_dir.parent.rmdir()
    except OSError:
        pass

    sha = build_dataset._sha256_file(final_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["counts"]["test_indic_heldout_v2"] = len(sorted_rows)
    manifest["sha256_hashes"]["test_indic_heldout_v2.csv"] = sha
    manifest["tier_distribution"]["test_indic_heldout_v2"] = build_dataset._tier_counts(sorted_rows)
    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(manifest, indent=2) + "\n")

    after_hashes = {p.name: build_dataset._sha256_file(p) for p in present_protected}
    assert before_hashes == after_hashes, "Protected CSV hashes changed!"
    print("[PASS] All protected CSV hashes unchanged.")
    print(f"test_indic_heldout_v2.csv sha256={sha}")

    make_indic_testset._print_tier_table("test_indic_heldout_v2", sorted_rows)
    sample_rng = random.Random(args.seed)
    print("\n15 sample passwords — test_indic_heldout_v2:")
    for r in sample_rng.sample(sorted_rows, min(15, len(sorted_rows))):
        print(f"  {r['password']:<34s} | {r['tier']:<11s} | score={r['score']} | {r['pattern_family']}")
    print(f"\nElapsed: {time.perf_counter() - t0:.2f}s")
    return 0


def main() -> None:
    default_workers = max(1, (os.cpu_count() or 2) - 1)
    parser = argparse.ArgumentParser(description="Generate and freeze test_indic_heldout_v2.csv.")
    parser.add_argument("--n", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--workers", type=int, default=default_workers)
    parser.add_argument("--stage-dir", type=Path, default=Path("scratch/v2_stage"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    raise SystemExit(run_build_indic_v2(args))


if __name__ == "__main__":
    main()
