"""Phase 6 Independence & Memorisation Evidence Study (Tasks 1-4).

Produces evidence only — does NOT modify shared/, ml/features.py, or any CSV.
Strictly obeys data rules:
- Fits/tunes on train.csv / val.csv only.
- Evaluates (a) and (b) ONCE each on test_general_v2.csv and test_indic_heldout_v2.csv.
- Reads (c) test metrics strictly from reproducibility/final_eval_results.json (never re-evaluates (c) on tests).
- Never opens test_indic_heldout_v3.csv, test_general.csv, test_freq_weak.csv, or test_indic_seen.csv.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ml import cache_features, cache_oracle_continuous, export_model, features, train_final
from reproducibility.independence import source_b_features

TIER_ORDER = list(cache_features.TIER_ORDER)
TIER_TO_ID = dict(cache_features.TIER_TO_ID)

WATCHED_HASH_PATHS = [
    "data/processed/train.csv",
    "data/processed/val.csv",
    "data/processed/test_general.csv",
    "data/processed/test_freq_weak.csv",
    "data/processed/test_indic_seen.csv",
    "data/processed/test_indic_heldout.csv",
    "data/processed/test_general_v2.csv",
    "data/processed/test_indic_heldout_v2.csv",
    "data/processed/test_indic_heldout_v3.csv",
    "shared/model.json",
    "shared/dict_ranks.json",
    "shared/indic_trigrams.json",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _metrics_block(yt: np.ndarray, yp: np.ndarray) -> dict[str, Any]:
    wm = yt == 0
    svs = (yt == 2) | (yt == 3)
    return {
        "n": int(len(yt)),
        "macro_f1": float(f1_score(yt, yp, labels=[0, 1, 2, 3], average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(yt, yp)),
        "uor": float(np.sum(wm & ((yp == 2) | (yp == 3))) / np.sum(wm)) if np.sum(wm) else 0.0,
        "ocr": float(np.sum(svs & (yp == 0)) / np.sum(svs)) if np.sum(svs) else 0.0,
        "overestimate": float(np.mean(yp > yt)),
        "underestimate": float(np.mean(yp < yt)),
    }


def _bootstrap_ci(yt: np.ndarray, yp: np.ndarray, n_resamples: int = 1000, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(yt)
    f1s = np.empty(n_resamples, dtype=np.float64)
    accs = np.empty(n_resamples, dtype=np.float64)
    uors = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt_b = yt[idx]
        yp_b = yp[idx]
        f1s[b] = f1_score(yt_b, yp_b, labels=[0, 1, 2, 3], average="macro", zero_division=0)
        accs[b] = accuracy_score(yt_b, yp_b)
        wm = yt_b == 0
        uors[b] = float(np.sum(wm & ((yp_b == 2) | (yp_b == 3))) / np.sum(wm)) if np.sum(wm) else 0.0
    return {
        "n_resamples": n_resamples,
        "seed": seed,
        "macro_f1": {
            "point": float(f1_score(yt, yp, labels=[0, 1, 2, 3], average="macro", zero_division=0)),
            "mean": float(np.mean(f1s)),
            "ci95_low": float(np.percentile(f1s, 2.5)),
            "ci95_high": float(np.percentile(f1s, 97.5)),
        },
        "accuracy": {
            "point": float(accuracy_score(yt, yp)),
            "mean": float(np.mean(accs)),
            "ci95_low": float(np.percentile(accs, 2.5)),
            "ci95_high": float(np.percentile(accs, 97.5)),
        },
        "uor": {
            "point": float(np.sum((yt == 0) & ((yp == 2) | (yp == 3))) / np.sum(yt == 0)),
            "mean": float(np.mean(uors)),
            "ci95_low": float(np.percentile(uors, 2.5)),
            "ci95_high": float(np.percentile(uors, 97.5)),
        },
    }


def _train_eval_5seed_val(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_orig_tr: np.ndarray,
    y_orig_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[dict[str, Any], XGBClassifier, np.ndarray]:
    """Train 5 seeds (1..5) for val mean+/-std, plus seed 42 model for train/val gap & test eval."""
    f1s, accs, uors = [], [], []
    for s in range(1, 6):
        cs = XGBClassifier(random_state=s, **train_final.XGB_08_PARAMS)
        cs.fit(X_tr, y_tr)
        yp = np.asarray(np.argmax(cs.predict_proba(X_val), axis=1), dtype=np.int8)
        m = _metrics_block(y_val, yp)
        f1s.append(m["macro_f1"])
        accs.append(m["accuracy"])
        uors.append(m["uor"])

    clf42 = XGBClassifier(random_state=42, **train_final.XGB_08_PARAMS)
    clf42.fit(X_tr, y_tr)
    p_val42 = clf42.predict_proba(X_val)
    yp_val42 = np.asarray(np.argmax(p_val42, axis=1), dtype=np.int8)
    yp_tr42_aug = np.asarray(np.argmax(clf42.predict_proba(X_tr), axis=1), dtype=np.int8)
    yp_tr42_orig = np.asarray(np.argmax(clf42.predict_proba(X_orig_tr), axis=1), dtype=np.int8)

    tr_aug_f1 = float(f1_score(y_tr, yp_tr42_aug, labels=[0, 1, 2, 3], average="macro", zero_division=0))
    tr_orig_f1 = float(f1_score(y_orig_tr, yp_tr42_orig, labels=[0, 1, 2, 3], average="macro", zero_division=0))
    val42_block = _metrics_block(y_val, yp_val42)

    summary = {
        "val_5seed": {
            "seeds": [1, 2, 3, 4, 5],
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_std": float(np.std(f1s)),
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "uor_mean": float(np.mean(uors)),
            "uor_std": float(np.std(uors)),
            "runs_macro_f1": [round(x, 6) for x in f1s],
        },
        "seed42_val": val42_block,
        "seed42_train_aug_macro_f1": tr_aug_f1,
        "seed42_train_orig_macro_f1": tr_orig_f1,
        "overfit_gap_aug_minus_val": tr_aug_f1 - val42_block["macro_f1"],
        "overfit_gap_orig_minus_val": tr_orig_f1 - val42_block["macro_f1"],
    }
    return summary, clf42, p_val42


def _read_csv_pw_tier_src(csv_path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    pws, tiers, srcs = [], [], []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            pws.append(row["password"])
            tiers.append(TIER_TO_ID[row["tier"]])
            srcs.append(row.get("source", ""))
    return pws, np.asarray(tiers, dtype=np.int8), np.asarray(srcs, dtype=object)


def main() -> None:
    t0 = time.perf_counter()
    hashes_before = {p: sha256_file(Path(p)) for p in WATCHED_HASH_PATHS}

    # Load existing cached train/val data + Source B LOO cache
    fc = cache_features.load_feature_cache()
    X_orig_c, y_orig = fc["X_train"], fc["y_train"]
    X_val_c, y_val = fc["X_val"], fc["y_val"]
    X_tr_c, y_tr_aug, _ = train_final.get_augmented_train_arrays("3x")

    sb = source_b_features.build_or_load_source_b_cache()
    X_tr_b = np.vstack([sb["X_train_b"], sb["X_m1_b"], sb["X_m2_b"], sb["X_m3_b"]])
    y_tr_b = np.concatenate([y_orig, sb["y_m"], sb["y_m"], sb["y_m"]])
    assert len(y_tr_b) == len(y_tr_aug) and np.array_equal(y_tr_b, y_tr_aug)
    X_val_b = sb["X_val_b"]

    # ------------------------------------------------------------------
    # TASK 1: INDEPENDENCE LADDER (train/val 5 seeds + seed 42; ONE v2 eval for (a),(b))
    # ------------------------------------------------------------------
    print("[Task 1] Training/evaluating (a) 24+3x, (b) Source B+F4+3x, (c) Shipped 30+3x on val...")
    sum_a, clf_a42, p_val_a = _train_eval_5seed_val(
        X_tr_c[:, :24], y_tr_aug, X_orig_c[:, :24], y_orig, X_val_c[:, :24], y_val
    )
    sum_b, clf_b42, p_val_b = _train_eval_5seed_val(
        X_tr_b, y_tr_aug, sb["X_train_b"], y_orig, X_val_b, y_val
    )
    sum_c, clf_c42, p_val_c = _train_eval_5seed_val(
        X_tr_c, y_tr_aug, X_orig_c, y_orig, X_val_c, y_val
    )

    # Confirm shipped model matches live XGB seed 42 on val
    model_obj = json.loads(Path("shared/model.json").read_text(encoding="utf-8"))
    exp_val_c = np.asarray(
        [export_model.predict_proba_from_exported(model_obj, X_val_c[i]) for i in range(len(X_val_c))],
        dtype=np.float64,
    )
    val_flips = int(np.sum(np.argmax(exp_val_c, axis=1) != np.argmax(p_val_c, axis=1)))
    assert val_flips == 0, f"Unexpected shipped model val flip count: {val_flips}"

    # Read stored (c) metrics on test_general_v2 & test_indic_heldout_v2 (NEVER re-evaluate c!)
    final_eval = json.loads(Path("reproducibility/final_eval_results.json").read_text(encoding="utf-8"))
    c_gen2 = final_eval["suites"]["test_general_v2"]["final"]
    c_gen2_ci = final_eval["suites"]["test_general_v2"]["bootstrap_95ci"]["final"]
    c_ind2 = final_eval["suites"]["test_indic_heldout_v2"]["final"]
    c_ind2_ci = final_eval["suites"]["test_indic_heldout_v2"]["bootstrap_95ci"]["final"]

    # Extract test_general_v2 and test_indic_heldout_v2 features ONCE for (a) and (b)
    lookup_b, _, _ = source_b_features.build_source_b_lookup()

    def _eval_v2_ab(csv_path: Path) -> tuple[dict[str, Any], list[str]]:
        pws, yt, _ = _read_csv_pw_tier_src(csv_path)
        # Extract base 24 + F4 once using empty dict, plus Source B [24..27]
        X_b = source_b_features.extract_source_b_matrix(pws, lookup_b)
        X_a = X_b[:, :24]
        yp_a = np.asarray(np.argmax(clf_a42.predict_proba(X_a), axis=1), dtype=np.int8)
        yp_b = np.asarray(np.argmax(clf_b42.predict_proba(X_b), axis=1), dtype=np.int8)
        return {
            "a_24_dropout": {**_metrics_block(yt, yp_a), "bootstrap_95ci": _bootstrap_ci(yt, yp_a)},
            "b_source_b_f4": {**_metrics_block(yt, yp_b), "bootstrap_95ci": _bootstrap_ci(yt, yp_b)},
        }, pws

    print("[Task 1] Evaluating (a) and (b) ONCE on test_general_v2 & test_indic_heldout_v2...")
    v2_gen, gen2_pws = _eval_v2_ab(Path("data/processed/test_general_v2.csv"))
    v2_ind, _ = _eval_v2_ab(Path("data/processed/test_indic_heldout_v2.csv"))

    v2_gen["c_shipped_stored"] = {
        "n": c_gen2["n"],
        "macro_f1": c_gen2["macro_f1"],
        "accuracy": c_gen2["accuracy"],
        "uor": c_gen2["uor"],
        "ocr": c_gen2["ocr"],
        "overestimate": c_gen2["overestimate"],
        "underestimate": c_gen2["underestimate"],
        "bootstrap_95ci": c_gen2_ci,
    }
    v2_ind["c_shipped_stored"] = {
        "n": c_ind2["n"],
        "macro_f1": c_ind2["macro_f1"],
        "accuracy": c_ind2["accuracy"],
        "uor": c_ind2["uor"],
        "ocr": c_ind2["ocr"],
        "overestimate": c_ind2["overestimate"],
        "underestimate": c_ind2["underestimate"],
        "bootstrap_95ci": c_ind2_ci,
    }

    def _decomp(va: float, vb: float, vc: float) -> dict[str, float]:
        tot = vc - va
        indep = vb - va
        zx = vc - vb
        return {
            "a": va,
            "b": vb,
            "c": vc,
            "total_gain_c_minus_a": tot,
            "indep_gain_b_minus_a": indep,
            "zxcvbn_list_gain_c_minus_b": zx,
            "pct_indep": (indep / tot * 100.0) if abs(tot) > 1e-12 else 0.0,
            "pct_zxcvbn_lists": (zx / tot * 100.0) if abs(tot) > 1e-12 else 0.0,
        }

    decomposition = {
        "val_5seed_macro_f1": _decomp(
            sum_a["val_5seed"]["macro_f1_mean"],
            sum_b["val_5seed"]["macro_f1_mean"],
            sum_c["val_5seed"]["macro_f1_mean"],
        ),
        "test_general_v2_macro_f1": _decomp(
            v2_gen["a_24_dropout"]["macro_f1"],
            v2_gen["b_source_b_f4"]["macro_f1"],
            v2_gen["c_shipped_stored"]["macro_f1"],
        ),
        "test_general_v2_uor": _decomp(
            v2_gen["a_24_dropout"]["uor"],
            v2_gen["b_source_b_f4"]["uor"],
            v2_gen["c_shipped_stored"]["uor"],
        ),
        "test_indic_heldout_v2_macro_f1": _decomp(
            v2_ind["a_24_dropout"]["macro_f1"],
            v2_ind["b_source_b_f4"]["macro_f1"],
            v2_ind["c_shipped_stored"]["macro_f1"],
        ),
        "test_indic_heldout_v2_uor": _decomp(
            v2_ind["a_24_dropout"]["uor"],
            v2_ind["b_source_b_f4"]["uor"],
            v2_ind["c_shipped_stored"]["uor"],
        ),
    }

    # ------------------------------------------------------------------
    # TASK 2: POPULARITY-RANK CHECK (val.csv source == seclists_top1m)
    # ------------------------------------------------------------------
    print("[Task 2] Popularity-rank check on val seclists_top1m...")
    val_pws, _, val_srcs = _read_csv_pw_tier_src(Path("data/processed/val.csv"))
    top1m_ranks: dict[str, int] = {}
    top1m_path = Path("data/raw/seclists_top1m.txt")
    with top1m_path.open("rb") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            pw = raw_line.rstrip(b"\r\n").decode("latin-1")
            if pw not in top1m_ranks:
                top1m_ranks[pw] = line_no

    oc = cache_oracle_continuous.load_continuous_cache()
    val_oracle_gl10 = oc["y_val_log10"]
    val_oracle_cut = np.asarray([cache_oracle_continuous.log10_to_tier_id(float(v)) for v in val_oracle_gl10], dtype=np.int8)
    assert np.array_equal(val_oracle_cut, y_val), "Oracle cache val tier mismatch!"

    top1m_idxs = [i for i, s in enumerate(val_srcs) if s == "seclists_top1m"]
    matched_idxs = [i for i in top1m_idxs if val_pws[i] in top1m_ranks]
    ranks_matched = np.asarray([top1m_ranks[val_pws[i]] for i in matched_idxs], dtype=np.float64)
    log10_ranks = np.log10(ranks_matched)

    tiers_vec = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    etier_a = (p_val_a @ tiers_vec)[matched_idxs]
    etier_b = (p_val_b @ tiers_vec)[matched_idxs]
    etier_c = (exp_val_c @ tiers_vec)[matched_idxs]
    oracle_matched = val_oracle_gl10[matched_idxs]

    def _sp(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        r, pval = spearmanr(x, y)
        return {"rho": float(r), "pvalue": float(pval)}

    popularity_check = {
        "n_val_seclists_top1m": len(top1m_idxs),
        "n_matched_in_raw": len(matched_idxs),
        "rank_min": int(np.min(ranks_matched)),
        "rank_median": float(np.median(ranks_matched)),
        "rank_max": int(np.max(ranks_matched)),
        "spearman_log10_rank_vs": {
            "model_a_expected_tier": _sp(log10_ranks, etier_a),
            "model_b_expected_tier": _sp(log10_ranks, etier_b),
            "model_c_expected_tier": _sp(log10_ranks, etier_c),
            "oracle_guesses_log10": _sp(log10_ranks, oracle_matched),
        },
    }

    # ------------------------------------------------------------------
    # TASK 3: DISAGREEMENT AUDIT ON VAL (shipped Model (c) vs oracle tier)
    # ------------------------------------------------------------------
    print("[Task 3] Disagreement audit on val...")
    yp_c_val = np.asarray(np.argmax(exp_val_c, axis=1), dtype=np.int8)
    diff = yp_c_val.astype(np.int16) - y_val.astype(np.int16)
    abs_diff = np.abs(diff)

    ge2_idxs = np.where(abs_diff >= 2)[0]
    eq1_idxs = np.where(abs_diff == 1)[0]

    cuts = (
        cache_oracle_continuous.BOUNDARY_WEAK_LOG10,
        cache_oracle_continuous.BOUNDARY_MOD_LOG10,
        cache_oracle_continuous.BOUNDARY_STRONG_LOG10,
    )
    near_025 = 0
    near_050 = 0
    for i in eq1_idxs:
        g = float(val_oracle_gl10[i])
        dist = min(abs(g - cuts[0]), abs(g - cuts[1]), abs(g - cuts[2]))
        if dist <= 0.25:
            near_025 += 1
        if dist <= 0.50:
            near_050 += 1

    # 20 deterministic stratified/diverse examples with >=2 tier disagreement
    ge2_sorted = sorted(
        ge2_idxs.tolist(),
        key=lambda i: (-int(abs_diff[i]), -int(diff[i]), val_srcs[i], val_pws[i]),
    )
    # Pick evenly spaced 20 examples across ge2_sorted (plus ensuring both +2/+3 and -2/-3 appear)
    neg_ge2 = [i for i in ge2_sorted if diff[i] <= -2]
    pos_ge2 = [i for i in ge2_sorted if diff[i] >= 2]
    pick_neg = [neg_ge2[int(j * len(neg_ge2) / 5)] for j in range(min(5, len(neg_ge2)))]
    need_pos = 20 - len(pick_neg)
    pick_pos = [pos_ge2[int(j * len(pos_ge2) / need_pos)] for j in range(min(need_pos, len(pos_ge2)))]
    examples_ge2 = []
    for i in pick_pos + pick_neg:
        examples_ge2.append({
            "password": val_pws[i],
            "source": str(val_srcs[i]),
            "oracle_tier": TIER_ORDER[int(y_val[i])],
            "model_c_tier": TIER_ORDER[int(yp_c_val[i])],
            "tier_diff": int(diff[i]),
            "guesses_log10": round(float(val_oracle_gl10[i]), 3),
        })

    disagreement_audit = {
        "n_val": int(len(y_val)),
        "exact_match_count": int(np.sum(abs_diff == 0)),
        "diff_1_count": int(len(eq1_idxs)),
        "diff_ge_2_count": int(len(ge2_idxs)),
        "diff_ge_2_pos_over": int(np.sum(diff >= 2)),
        "diff_ge_2_neg_under": int(np.sum(diff <= -2)),
        "diff_eq_3_count": int(np.sum(abs_diff == 3)),
        "diff_1_within_0_25_log10_count": near_025,
        "diff_1_within_0_25_log10_share": near_025 / len(eq1_idxs) if len(eq1_idxs) else 0.0,
        "diff_1_within_0_50_log10_count": near_050,
        "diff_1_within_0_50_log10_share": near_050 / len(eq1_idxs) if len(eq1_idxs) else 0.0,
        "examples_20": examples_ge2,
    }

    # ------------------------------------------------------------------
    # TASK 4: MEMORISATION CHECKS (train-val gap + exact & stem overlap counts)
    # ------------------------------------------------------------------
    print("[Task 4] Memorisation & overlap checks...")
    train_pws: list[str] = []
    with Path("data/processed/train.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            train_pws.append(row["password"])
    # Reuses gen2_pws already read during Task 1 single pass

    def _stem_alpha_only(pw: str) -> str:
        return re.sub(r"[^a-z]+", "", pw.lower())

    def _stem_strip_tail(pw: str) -> str:
        return re.sub(r"[^a-z]+$", "", pw.lower())

    train_exact = set(train_pws)
    train_stems_alpha = {s for s in (_stem_alpha_only(p) for p in train_pws) if len(s) >= 3}
    train_stems_tail = {s for s in (_stem_strip_tail(p) for p in train_pws) if len(s) >= 3}

    def _overlap_stats(pws: list[str]) -> dict[str, Any]:
        n = len(pws)
        ex = sum(1 for p in pws if p in train_exact)
        sa = sum(1 for p in pws if len(_stem_alpha_only(p)) >= 3 and _stem_alpha_only(p) in train_stems_alpha)
        st = sum(1 for p in pws if len(_stem_strip_tail(p)) >= 3 and _stem_strip_tail(p) in train_stems_tail)
        return {
            "n": n,
            "exact_overlap_count": ex,
            "exact_overlap_pct": ex / n * 100.0,
            "stem_alpha_only_ge3_count": sa,
            "stem_alpha_only_ge3_pct": sa / n * 100.0,
            "stem_strip_tail_ge3_count": st,
            "stem_strip_tail_ge3_pct": st / n * 100.0,
        }

    memorisation = {
        "train_val_gaps": {
            "a_24_dropout": {
                "train_aug_f1": sum_a["seed42_train_aug_macro_f1"],
                "train_orig_f1": sum_a["seed42_train_orig_macro_f1"],
                "val_f1": sum_a["seed42_val"]["macro_f1"],
                "gap_aug": sum_a["overfit_gap_aug_minus_val"],
                "gap_orig": sum_a["overfit_gap_orig_minus_val"],
            },
            "b_source_b_f4": {
                "train_aug_f1": sum_b["seed42_train_aug_macro_f1"],
                "train_orig_f1": sum_b["seed42_train_orig_macro_f1"],
                "val_f1": sum_b["seed42_val"]["macro_f1"],
                "gap_aug": sum_b["overfit_gap_aug_minus_val"],
                "gap_orig": sum_b["overfit_gap_orig_minus_val"],
            },
            "c_shipped": {
                "train_aug_f1": sum_c["seed42_train_aug_macro_f1"],
                "train_orig_f1": sum_c["seed42_train_orig_macro_f1"],
                "val_f1": sum_c["seed42_val"]["macro_f1"],
                "gap_aug": sum_c["overfit_gap_aug_minus_val"],
                "gap_orig": sum_c["overfit_gap_orig_minus_val"],
            },
        },
        "overlap_vs_train": {
            "train_exact_unique": len(train_exact),
            "train_stem_alpha_only_unique": len(train_stems_alpha),
            "train_stem_strip_tail_unique": len(train_stems_tail),
            "val": _overlap_stats(val_pws),
            "test_general_v2": _overlap_stats(gen2_pws),
        },
    }

    hashes_after = {p: sha256_file(Path(p)) for p in WATCHED_HASH_PATHS}
    assert hashes_before == hashes_after, "Protected file hash changed!"

    out = {
        "schema_version": "1.0",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "source_b_meta": sb["meta"],
        "task1_ladder": {
            "val_summary": {"a": sum_a, "b": sum_b, "c": sum_c},
            "test_general_v2": v2_gen,
            "test_indic_heldout_v2": v2_ind,
            "decomposition": decomposition,
        },
        "task2_popularity": popularity_check,
        "task3_disagreement_val": disagreement_audit,
        "task4_memorisation": memorisation,
        "hashes_before": hashes_before,
        "hashes_after": hashes_after,
    }
    out_path = Path("scratch/independence_results.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Done in {out['elapsed_s']}s -> {out_path}; all 12 watched hashes unchanged.")


if __name__ == "__main__":
    main()
