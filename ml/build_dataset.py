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
import multiprocessing
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any
from zxcvbn import zxcvbn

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


def _init_oracle_worker(user_inputs: list[str]) -> None:
    global _WORKER_USER_INPUTS
    _WORKER_USER_INPUTS = user_inputs


def _oracle_label_worker(password: str) -> int:
    return int(zxcvbn(password, user_inputs=_WORKER_USER_INPUTS)["score"])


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

    # 4. synthetic_strong: 55,000 at n=200k, proportional across pattern_subtype
    strong_pool = pools["synthetic_strong"]
    strong_target = round(55000 * scale)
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
) -> None:
    passwords = [r["password"] for r in rows]
    total = len(passwords)
    if total == 0:
        return

    scores: list[int] = []
    t0 = time.perf_counter()
    printed_estimate = False

    if workers <= 1:
        _init_oracle_worker(user_inputs)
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
            initargs=(user_inputs,),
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
    while True:
        total = sum(len(by_tier[t]) for t in TIER_ORDER)
        if total == 0:
            break
        over_tiers = [t for t in TIER_ORDER if len(by_tier[t]) > 0.45 * total]
        if not over_tiers:
            break

        # Pick the most over-represented tier that still has non-synthetic_indic rows
        over_tiers.sort(key=lambda t: (-len(by_tier[t]), t))
        progressed = False
        for tier in over_tiers:
            tier_rows = by_tier[tier]
            protected = [r for r in tier_rows if r["source"] == "synthetic_indic"]
            removable = [r for r in tier_rows if r["source"] != "synthetic_indic"]
            if not removable:
                continue
            other_total = total - len(tier_rows)
            max_keep_total = int((0.45 * other_total) / 0.55)
            keep_removable = max(0, max_keep_total - len(protected))
            if keep_removable < len(removable):
                kept = protected + rng.sample(removable, keep_removable)
                dropped_count += len(removable) - keep_removable
                by_tier[tier] = kept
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


def run_build(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    raw_dir: Path = args.raw
    out_dir: Path = args.out_dir
    lex_full_path = Path("data/lexicon_full.json")
    shared_lex_path = Path("shared/lexicon.json")
    manifest_path = Path("data/test_manifest.json")

    if not args.dry_run and manifest_path.exists():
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
    sampled_rows, sample_warnings = _sample_sources(pools, args.n, rng)
    for w in sample_warnings:
        print(f"WARNING: {w}")

    _oracle_label_all(sampled_rows, sorted(full_tokens), args.workers)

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
        manifest["schema_version"] = "1.0"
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
        "--force",
        action="store_true",
        help="Allow overwriting non-empty sha256_hashes in data/test_manifest.json.",
    )
    args = parser.parse_args()
    raise SystemExit(run_build(args))


if __name__ == "__main__":
    main()
