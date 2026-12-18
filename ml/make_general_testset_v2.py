"""Generate and freeze independent general v2 test set (seed 4242, disjoint from all 6 v1 CSVs).

Owner: Member 2 (Phase 0a)
Inputs: data/raw/*, data/lexicon_full.json, data/processed/{train,val,test_general,test_freq_weak,test_indic_seen,test_indic_heldout}.csv
Outputs: data/processed/test_general_v2.csv, updated data/test_manifest.json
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

from ml import build_dataset

EXISTING_V1_CSVS: tuple[str, ...] = (
    "train.csv",
    "val.csv",
    "test_general.csv",
    "test_freq_weak.csv",
    "test_indic_seen.csv",
    "test_indic_heldout.csv",
)


def _load_passwords_set(paths: list[Path]) -> set[str]:
    out: set[str] = set()
    for p in paths:
        with p.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                pw = row.get("password")
                if pw is not None:
                    out.add(pw)
    return out


def _print_tier_table(rows: list[dict[str, Any]]) -> None:
    counts = build_dataset._tier_counts(rows)
    total = len(rows)
    print(f"\nTier distribution — test_general_v2 (n={total}):")
    for t in build_dataset.TIER_ORDER:
        cnt = counts[t]
        pct = (100.0 * cnt / total) if total else 0.0
        print(f"  {t:<12s}: {cnt:5d} ({pct:5.1f}%)")
    src_counts = Counter(r["source"] for r in rows)
    print("  Sources:", dict(sorted(src_counts.items())))


def run_build_v2(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    raw_dir: Path = args.raw
    out_dir: Path = args.out_dir
    stage_dir: Path = args.stage_dir
    manifest_path = Path("data/test_manifest.json")
    final_path = out_dir / "test_general_v2.csv"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing_hashes = manifest.get("sha256_hashes") or {}
    if (final_path.exists() or bool(existing_hashes.get("test_general_v2.csv"))) and not args.force:
        print(
            "ABORT: test_general_v2.csv or its manifest hash already exists. Pass --force to override.",
            file=sys.stderr,
        )
        return 1

    # Protect all 6 existing CSVs (+ sanity_benchmark.csv if present)
    existing_paths = [out_dir / n for n in EXISTING_V1_CSVS]
    before_hashes = {n: build_dataset._sha256_file(out_dir / n) for n in EXISTING_V1_CSVS}
    forb_paths = list(existing_paths)
    sanity_path = out_dir / "sanity_benchmark.csv"
    if sanity_path.exists():
        forb_paths.append(sanity_path)
    forbidden = _load_passwords_set(forb_paths)

    full_lex_data = json.loads(Path("data/lexicon_full.json").read_text(encoding="utf-8"))
    full_tokens = build_dataset._flatten_lexicon_categories(full_lex_data)

    # Rebuild clean pools identically to build_dataset, then remove passwords in any of the 6 CSVs
    dropped = {"non_ascii": 0, "over_128": 0, "empty": 0, "duplicates": 0}
    seen_passwords: set[str] = set()
    pools: dict[str, list[dict[str, Any]]] = {}
    raw_specs = [
        ("seclists_top1m", raw_dir / "seclists_top1m.txt", "txt", True, None),
        ("rockyou", raw_dir / "rockyou_sample.txt", "txt", False, None),
        ("seclists_common_10k", raw_dir / "seclists_common_10k.txt", "txt", False, None),
        ("synthetic_strong", raw_dir / "synthetic_strong.csv", "csv", False, "pattern_subtype"),
        ("synthetic_indic", raw_dir / "synthetic_indic_counterexamples.csv", "csv", False, None),
    ]
    for source_name, path, kind, track_rank, subtype_col in raw_specs:
        if kind == "txt":
            rows, _ = build_dataset._read_txt_source(
                path, source_name, seen_passwords, dropped, track_rank=track_rank
            )
        else:
            rows, _ = build_dataset._read_csv_source(
                path, source_name, seen_passwords, dropped, subtype_col=subtype_col
            )
        pools[source_name] = [r for r in rows if r["password"] not in forbidden]

    rng = random.Random(args.seed)
    # Sample proportionally to build_dataset._sample_sources (60:50:110:25) so post-balance count >= 17,500
    scale_n = args.sample_scale_n
    top1m_pool = pools["seclists_top1m"]
    top20k = [r for r in top1m_pool if r["rank"] <= 20000]
    tail = [r for r in top1m_pool if r["rank"] > 20000]
    top1m_target = round(scale_n * (60000 / 245000))
    rock_target = round(scale_n * (50000 / 245000))
    strong_target = round(scale_n * (110000 / 245000))
    indic_target = min(len(pools["synthetic_indic"]), scale_n - top1m_target - rock_target - strong_target)

    chosen_top20k = rng.sample(top20k, min(len(top20k), top1m_target // 3))
    chosen_tail = rng.sample(tail, max(0, top1m_target - len(chosen_top20k)))
    sampled_rows: list[dict[str, Any]] = []
    sampled_rows.extend(chosen_top20k)
    sampled_rows.extend(chosen_tail)
    sampled_rows.extend(rng.sample(pools["rockyou"], rock_target))
    sampled_rows.extend(
        build_dataset._sample_proportional_by_subtype(pools["synthetic_strong"], strong_target, rng)
    )
    sampled_rows.extend(rng.sample(pools["synthetic_indic"], indic_target))

    # Oracle label + exact same tier-balance mechanism; NO held-out leak filter (same as test_general)
    build_dataset._oracle_label_all(sampled_rows, sorted(full_tokens), args.workers)
    balanced_rows, bal_dropped = build_dataset._balance_tiers(sampled_rows, rng)
    print(f"Tier balance dropped: {bal_dropped} | final count={len(balanced_rows)}")

    stage_path = stage_dir / "test_general_v2.csv"
    sorted_rows = build_dataset._write_split_csv(stage_path, balanced_rows)

    # Self-checks in stage dir
    print("\n=== STAGE SELF-CHECK (test_general_v2) ===")
    ok = True
    pws = [r["password"] for r in sorted_rows]
    pw_set = set(pws)
    if len(pw_set) == len(sorted_rows) and len(sorted_rows) >= 17500:
        print(f"[PASS] Unique rows & count: {len(sorted_rows)} unique passwords.")
    else:
        print(f"[FAIL] Uniqueness/count issue: unique={len(pw_set)}/{len(sorted_rows)}")
        ok = False

    bad_ascii = sum(1 for pw in pws if build_dataset._classify_clean(pw) is not None)
    if bad_ascii == 0:
        print("[PASS] Character domain: all rows are printable ASCII (0x20-0x7E) with len 1..128.")
    else:
        print(f"[FAIL] Character domain: {bad_ascii} out-of-domain rows.")
        ok = False

    overlap = pw_set & forbidden
    if not overlap:
        print("[PASS] Disjointness: 0 overlap with all 6 existing v1 CSVs.")
    else:
        print(f"[FAIL] Disjointness: {len(overlap)} overlapping passwords with v1 CSVs.")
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
    except OSError:
        pass

    sha = build_dataset._sha256_file(final_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["counts"]["test_general_v2"] = len(sorted_rows)
    manifest["sha256_hashes"]["test_general_v2.csv"] = sha
    manifest["tier_distribution"]["test_general_v2"] = build_dataset._tier_counts(sorted_rows)
    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(manifest, indent=2) + "\n")

    after_hashes = {n: build_dataset._sha256_file(out_dir / n) for n in EXISTING_V1_CSVS}
    assert before_hashes == after_hashes, "Protected v1 CSV hashes changed!"
    print("[PASS] All 6 existing v1 CSV hashes unchanged.")
    print(f"test_general_v2.csv sha256={sha}")

    _print_tier_table(sorted_rows)
    sample_rng = random.Random(args.seed)
    print("\n15 sample passwords — test_general_v2:")
    for r in sample_rng.sample(sorted_rows, min(15, len(sorted_rows))):
        print(f"  {r['password']:<30s} | {r['tier']:<11s} | score={r['score']} | {r['source']}")
    print(f"\nElapsed: {time.perf_counter() - t0:.2f}s")
    return 0


def main() -> None:
    default_workers = max(1, (os.cpu_count() or 2) - 1)
    parser = argparse.ArgumentParser(description="Generate and freeze test_general_v2.csv.")
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--sample-scale-n", type=int, default=58000)
    parser.add_argument("--workers", type=int, default=default_workers)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--stage-dir", type=Path, default=Path("scratch/v2_stage"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    raise SystemExit(run_build_v2(args))


if __name__ == "__main__":
    main()
