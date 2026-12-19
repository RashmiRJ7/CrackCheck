"""Train and compare 2x vs 3x token-dropout models on 30 features, applying the pre-registered rule.

Owner: Member 2
Inputs: data/processed/train.csv, val.csv, data/processed/cache/features_cache.npz,
        shared/lexicon.json, shared/dict_ranks.json, shared/indic_trigrams.json
Outputs: data/processed/cache/aug_train_cache.npz (+ meta), data/processed/models/train_final_summary.json
Never opens any test CSV (v1 or v2).
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from xgboost import XGBClassifier

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import build_dataset, build_feature_data, cache_features, features

XGB_08_PARAMS: dict[str, Any] = {
    "n_estimators": 60,
    "max_depth": 10,
    "learning_rate": 0.1,
    "min_child_weight": 10,
    "reg_lambda": 1.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "objective": "multi:softprob",
    "num_class": 4,
    "eval_metric": "mlogloss",
    "n_jobs": -1,
}


def build_sample_weights(
    y: np.ndarray, profile: str = "uniform", n_orig: int | None = None
) -> np.ndarray | None:
    """Build deterministic training sample weights without affecting exported JSON inference."""
    if not profile or profile == "uniform":
        return None
    n = len(y)
    w = np.ones(n, dtype=np.float32)
    if profile == "boost_weak_strong":
        w[y == 0] = 1.25
        w[y == 2] = 1.35
    elif profile == "boost_strong":
        w[y == 0] = 1.10
        w[y == 1] = 1.05
        w[y == 2] = 1.40
    elif profile == "boost_masked_ws":
        w[y == 0] = 1.15
        w[y == 2] = 1.25
        if n_orig is not None and n_orig < n:
            is_masked = np.arange(n) >= n_orig
            w[is_masked & (y == 0)] *= 1.35
            w[is_masked & (y == 1)] *= 1.15
            w[is_masked & (y == 2)] *= 1.40
            w[is_masked & (y == 3)] *= 1.15
    else:
        raise ValueError(f"Unknown sample_weight_profile: {profile}")
    return w

DEFAULT_SUMMARY_PATH = Path("data/processed/models/train_final_summary.json")


def _build_indic_folds(
    seen_indic: set[str], n_folds: int = 5, seed: int = 42
) -> tuple[dict[str, int], list[set[str]]]:
    rng = random.Random(seed)
    toks = sorted(seen_indic)
    rng.shuffle(toks)
    folds: list[set[str]] = [set() for _ in range(n_folds)]
    fold_of: dict[str, int] = {}
    for idx, tok in enumerate(toks):
        k = idx % n_folds
        folds[k].add(tok)
        fold_of[tok] = k
    return fold_of, folds


def _find_present_indic_folds(
    pw: str, seen_indic: set[str], max_tok: int, fold_of: dict[str, int]
) -> list[int]:
    norm = features.normalise_leet(features.sanitize_and_cap(pw))
    n = len(norm)
    if n < 4:
        return []
    present: set[int] = set()
    i = 0
    while i < n:
        found = 0
        lim = max_tok if max_tok < n - i else n - i
        for length in range(lim, 3, -1):
            sub = norm[i : i + length]
            if sub in seen_indic:
                present.add(fold_of[sub])
                found = length
                break
        if found > 0:
            i += found
        else:
            i += 1
    return sorted(present)


def _extract_masked_row(
    pw: str,
    base_row_30: np.ndarray,
    lex_k: dict[str, Any],
    dict_k: dict[str, Any],
    trig_k: dict[str, Any],
) -> np.ndarray:
    """Recompute lexicon, dict, and F4 columns with one fold masked; preserve [0..17] structure."""
    full_vec = features.extract(
        pw,
        lexicon=lex_k,
        dict_ranks=dict_k,
        indic_trigrams=trig_k,
    )
    out = np.asarray(full_vec, dtype=np.float32)
    return out


def build_augmented_copies(
    train_csv: Path = cache_features.DEFAULT_TRAIN_CSV,
    shared_lex_path: Path = cache_features.SHARED_LEXICON_PATH,
    dict_ranks_path: Path = cache_features.SHARED_DICT_RANKS_PATH,
    cache_dir: Path = cache_features.DEFAULT_CACHE_DIR,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    """Build or load cached 1x and 2nd/3rd masked training copies with OOF F4 trigrams."""
    npz_path = cache_dir / "aug_train_cache.npz"
    meta_path = cache_dir / "aug_train_meta.json"
    fc = cache_features.load_feature_cache(cache_dir=cache_dir, train_csv=train_csv)
    hashes = dict(fc["meta"]["hashes"])

    if not force and npz_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("hashes") == hashes
            and meta.get("feature_names") == list(features.FEATURE_NAMES)
            and meta.get("seed") == seed
        ):
            with np.load(npz_path, allow_pickle=False) as d:
                return {
                    "X_m1": d["X_m1"],
                    "y_m1": d["y_m1"],
                    "X_m2": d["X_m2"],
                    "y_m2": d["y_m2"],
                    "X_m3": d["X_m3"],
                    "y_m3": d["y_m3"],
                    "meta": meta,
                    "cache_hit": True,
                }

    t0 = time.perf_counter()
    X_tr_orig: np.ndarray = fc["X_train"]
    y_tr_orig: np.ndarray = fc["y_train"]

    lex_full = features.load_lexicon(shared_lex_path)
    dict_full = features.load_dict_ranks(dict_ranks_path)
    seen_indic: set[str] = lex_full["indic"]
    common_full: set[str] = lex_full["common"]
    ranks_full: dict[str, int] = dict_full["ranks"]
    max_indic_tok = int(lex_full["indic_max"])

    # Training-only OOF F4 background DF (from train.csv real-leak rows)
    bg_df: Counter[str] = build_feature_data.extract_train_real_bg_df(train_csv)
    fold_of, folds = _build_indic_folds(seen_indic, n_folds=5, seed=seed)

    # Assert 0 held-out leakage inside offline folds / background if lexicon_full exists
    full_lex_path = Path("data/lexicon_full.json")
    if full_lex_path.exists():
        held_out = build_feature_data.load_held_out_set(full_lex_path, shared_lex_path)
        assert not (seen_indic & held_out), "Held-out token inside seen_indic!"
        assert not (set(bg_df.keys()) & held_out), "Held-out token inside train real background!"

    # Build 5 fold-masked lookup tables & training-only OOF F4 trigram tables (never shipped)
    fold_resources: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for k in range(5):
        fk = folds[k]
        ind_k = seen_indic - fk
        com_k = common_full - fk
        ranks_k = {
            w: r
            for w, r in ranks_full.items()
            if w not in fk and features.normalise_leet(w) not in fk
        }
        lex_k = {
            "indic": ind_k,
            "common": com_k,
            "indic_max": max((len(t) for t in ind_k), default=0),
            "common_max": max((len(t) for t in com_k), default=0),
        }
        dict_k = {
            "ranks": ranks_k,
            "max_tok": max((len(w) for w in ranks_k), default=0),
        }
        # Out-of-fold F4 excluding fold k from both positive Indic tokens and background
        filtered_bg = Counter(
            {
                t: c
                for t, c in bg_df.items()
                if c >= 2 and t not in ind_k and t not in fk
            }
        )
        llr_k = build_feature_data.compute_trigram_llr_table(ind_k, filtered_bg)
        trig_k = {"llr": llr_k, "default_llr": 0.0}
        fold_resources.append((lex_k, dict_k, trig_k))

    train_pws: list[str] = []
    with train_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            train_pws.append(row["password"])
    assert len(train_pws) == len(y_tr_orig)

    rng = random.Random(seed)
    m1_rows, m2_rows, m3_rows = [], [], []
    m_y = []

    for idx, pw in enumerate(train_pws):
        pfolds = _find_present_indic_folds(pw, seen_indic, max_indic_tok, fold_of)
        if not pfolds:
            continue
        k1 = rng.choice(pfolds)
        lex_k1, dict_k1, trig_k1 = fold_resources[k1]
        r1 = _extract_masked_row(pw, X_tr_orig[idx], lex_k1, dict_k1, trig_k1)
        m1_rows.append(r1)

        if len(pfolds) >= 2:
            rem = [f for f in pfolds if f != k1]
            k2 = rng.choice(rem)
            lex_k2, dict_k2, trig_k2 = fold_resources[k2]
            r2 = _extract_masked_row(pw, X_tr_orig[idx], lex_k2, dict_k2, trig_k2)
        else:
            k2 = k1
            r2 = r1
        m2_rows.append(r2)

        if len(pfolds) >= 3:
            rem3 = [f for f in pfolds if f not in (k1, k2)]
            k3 = rng.choice(rem3)
            lex_k3, dict_k3, trig_k3 = fold_resources[k3]
            r3 = _extract_masked_row(pw, X_tr_orig[idx], lex_k3, dict_k3, trig_k3)
        else:
            r3 = r1
        m3_rows.append(r3)
        m_y.append(int(y_tr_orig[idx]))

    X_m1 = np.asarray(m1_rows, dtype=np.float32)
    X_m2 = np.asarray(m2_rows, dtype=np.float32)
    X_m3 = np.asarray(m3_rows, dtype=np.float32)
    y_m = np.asarray(m_y, dtype=np.int8)

    y_m_counts = {
        cache_features.TIER_ORDER[c]: int(np.sum(y_m == c)) for c in range(4)
    }
    meta = {
        "schema_version": "1.0",
        "seed": seed,
        "n_folds": 5,
        "n_train_orig": int(len(y_tr_orig)),
        "n_indic_masked_per_copy": int(len(y_m)),
        "y_masked_class_counts": y_m_counts,
        "hashes": hashes,
        "feature_names": list(features.FEATURE_NAMES),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(npz_path, X_m1=X_m1, y_m1=y_m, X_m2=X_m2, y_m2=y_m, X_m3=X_m3, y_m3=y_m)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[AUG] Built 3x masked copies: n_per_copy={len(y_m)} | class_counts={y_m_counts} | elapsed={meta['elapsed_seconds']}s")
    return {
        "X_m1": X_m1,
        "y_m1": y_m,
        "X_m2": X_m2,
        "y_m2": y_m,
        "X_m3": X_m3,
        "y_m3": y_m,
        "meta": meta,
        "cache_hit": False,
    }


def get_augmented_train_arrays(
    strength: str,
    cache_dir: Path = cache_features.DEFAULT_CACHE_DIR,
    seed: int = 42,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return (X_train_aug, y_train_aug, aug_meta) for strength in {'0x', '1x', '2x', '3x'}."""
    fc = cache_features.load_feature_cache(cache_dir=cache_dir)
    X0, y0 = fc["X_train"], fc["y_train"]
    if strength == "0x":
        return X0, y0, {"strength": "0x", "seed": seed, "n_folds": 5, "n_orig": int(len(y0)), "n_masked": 0, "n_total": int(len(y0))}

    aug = build_augmented_copies(cache_dir=cache_dir, seed=seed, force=force)
    if strength == "1x":
        Xa = np.vstack([X0, aug["X_m1"]])
        ya = np.concatenate([y0, aug["y_m1"]])
    elif strength == "2x":
        Xa = np.vstack([X0, aug["X_m1"], aug["X_m2"]])
        ya = np.concatenate([y0, aug["y_m1"], aug["y_m2"]])
    elif strength == "3x":
        Xa = np.vstack([X0, aug["X_m1"], aug["X_m2"], aug["X_m3"]])
        ya = np.concatenate([y0, aug["y_m1"], aug["y_m2"], aug["y_m3"]])
    else:
        raise ValueError(f"Unsupported augmentation strength: {strength}")

    meta = {
        "strength": strength,
        "seed": seed,
        "n_folds": 5,
        "oof_f4_for_masked": True,
        "n_orig": int(len(y0)),
        "n_masked": int(len(ya) - len(y0)),
        "n_total": int(len(ya)),
    }
    return Xa, ya, meta


def build_val_masked_matrix(
    val_csv: Path = cache_features.DEFAULT_VAL_CSV,
    shared_lex_path: Path = cache_features.SHARED_LEXICON_PATH,
    dict_ranks_path: Path = cache_features.SHARED_DICT_RANKS_PATH,
    train_csv: Path = cache_features.DEFAULT_TRAIN_CSV,
    cache_dir: Path = cache_features.DEFAULT_CACHE_DIR,
    seed: int = 42,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 5-fold Indic-masked validation matrix matching val_csv to test unseen-token generalization."""
    npz_path = cache_dir / "aug_val_cache.npz"
    meta_path = cache_dir / "aug_val_meta.json"
    fc = cache_features.load_feature_cache(cache_dir=cache_dir)
    hashes = dict(fc["meta"]["hashes"])
    if not force and npz_path.exists() and meta_path.exists():
        vmeta = json.loads(meta_path.read_text(encoding="utf-8"))
        if vmeta.get("hashes") == hashes and vmeta.get("seed") == seed:
            with np.load(npz_path, allow_pickle=False) as d:
                if d["X_val_masked"].shape == fc["X_val"].shape:
                    return d["X_val_masked"], d["y_val"], d["indic_mask"]

    X_val_orig: np.ndarray = fc["X_val"]
    y_val: np.ndarray = fc["y_val"]
    lex_full = features.load_lexicon(shared_lex_path)
    dict_full = features.load_dict_ranks(dict_ranks_path)
    seen_indic: set[str] = lex_full["indic"]
    common_full: set[str] = lex_full["common"]
    ranks_full: dict[str, int] = dict_full["ranks"]
    max_indic_tok = int(lex_full["indic_max"])

    bg_df: Counter[str] = build_feature_data.extract_train_real_bg_df(train_csv)
    fold_of, folds = _build_indic_folds(seen_indic, n_folds=5, seed=seed)

    fold_resources: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for k in range(5):
        fk = folds[k]
        ind_k = seen_indic - fk
        com_k = common_full - fk
        ranks_k = {
            w: r
            for w, r in ranks_full.items()
            if w not in fk and features.normalise_leet(w) not in fk
        }
        lex_k = {
            "indic": ind_k,
            "common": com_k,
            "indic_max": max((len(t) for t in ind_k), default=0),
            "common_max": max((len(t) for t in com_k), default=0),
        }
        dict_k = {"ranks": ranks_k, "max_tok": max((len(w) for w in ranks_k), default=0)}
        filtered_bg = Counter(
            {t: c for t, c in bg_df.items() if c >= 2 and t not in ind_k and t not in fk}
        )
        llr_k = build_feature_data.compute_trigram_llr_table(ind_k, filtered_bg)
        trig_k = {"llr": llr_k, "default_llr": 0.0}
        fold_resources.append((lex_k, dict_k, trig_k))

    val_pws: list[str] = []
    with val_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            val_pws.append(row["password"])
    assert len(val_pws) == len(y_val)

    rng = random.Random(seed + 1)
    rows_out: list[np.ndarray] = []
    has_indic: list[bool] = []
    for idx, pw in enumerate(val_pws):
        pfolds = _find_present_indic_folds(pw, seen_indic, max_indic_tok, fold_of)
        if not pfolds:
            rows_out.append(X_val_orig[idx])
            has_indic.append(False)
        else:
            k = rng.choice(pfolds)
            lex_k, dict_k, trig_k = fold_resources[k]
            rows_out.append(_extract_masked_row(pw, X_val_orig[idx], lex_k, dict_k, trig_k))
            has_indic.append(True)

    X_val_masked = np.asarray(rows_out, dtype=np.float32)
    indic_mask = np.asarray(has_indic, dtype=bool)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(npz_path, X_val_masked=X_val_masked, y_val=y_val, indic_mask=indic_mask)
    meta_path.write_text(
        json.dumps({"seed": seed, "hashes": hashes, "n_masked": int(np.sum(indic_mask))}, indent=2) + "\n",
        encoding="utf-8",
    )
    return X_val_masked, y_val, indic_mask


def _compute_metrics_block(
    yt: np.ndarray, yp: np.ndarray, probs: np.ndarray | None = None
) -> dict[str, Any]:
    weak_m = yt == 0
    strong_m = yt == 2
    strong_vs_m = (yt == 2) | (yt == 3)
    out: dict[str, Any] = {
        "n": int(len(yt)),
        "macro_f1": float(f1_score(yt, yp, average="macro")),
        "accuracy": float(accuracy_score(yt, yp)),
        "uor": float(np.sum(weak_m & ((yp == 2) | (yp == 3))) / np.sum(weak_m)) if np.sum(weak_m) else 0.0,
        "ocr": float(np.sum(strong_vs_m & (yp == 0)) / np.sum(strong_vs_m)) if np.sum(strong_vs_m) else 0.0,
        "strong_to_vs": float(np.sum(strong_m & (yp == 3)) / np.sum(strong_m)) if np.sum(strong_m) else 0.0,
        "overestimate": float(np.mean(yp > yt)),
        "underestimate": float(np.mean(yp < yt)),
    }
    if probs is not None and len(yt) > 0:
        clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
        out["log_loss"] = float(-np.mean(np.log(clipped[np.arange(len(yt)), yt])))
        mod_strong_m = (yt == 1) | (yt == 2)
        if np.sum(mod_strong_m) > 0:
            ms_probs = probs[mod_strong_m]
            ms_pred = yp[mod_strong_m]
            ms_y = yt[mod_strong_m]
            margins = np.abs(ms_probs[:, 2] - ms_probs[:, 1])
            out["borderline_mod_strong_acc"] = float(np.mean(ms_pred == ms_y))
            out["borderline_mod_strong_mean_margin"] = float(np.mean(margins))
    return out


def _estimate_compact_export_bytes(clf: XGBClassifier) -> tuple[int, int, int]:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "xgb.json"
        clf.save_model(p)
        raw = json.loads(p.read_text(encoding="utf-8"))
    gb = raw["learner"]["gradient_booster"]["model"]
    trees = gb["trees"]
    total_nodes = 0
    compact_trees = []
    for t in trees:
        left = [int(x) for x in t["left_children"]]
        right = [int(x) for x in t["right_children"]]
        si = t["split_indices"]
        sc = t["split_conditions"]
        total_nodes += len(left)
        compact_trees.append({
            "left": left,
            "right": right,
            "feat": [int(si[i]) if left[i] != -1 else -1 for i in range(len(left))],
            "thresh": [float(f"{float(np.float32(sc[i])):.9g}") if left[i] != -1 else 0 for i in range(len(left))],
            "leaf": [float(f"{float(np.float32(sc[i])):.9g}") if left[i] == -1 else 0.0 for i in range(len(left))],
        })
    obj = {
        "schema_version": "1.0",
        "model_type": "xgboost",
        "split_operator": "<",
        "classes": list(cache_features.TIER_ORDER),
        "n_classes": 4,
        "feature_names": list(features.FEATURE_NAMES),
        "tree_info": [int(c) for c in gb["tree_info"]],
        "trees": compact_trees,
    }
    return len(json.dumps(obj, separators=(",", ":")).encode("utf-8")), len(trees), total_nodes


def evaluate_strength(
    strength: str,
    X_val: np.ndarray,
    y_val: np.ndarray,
    sources_val: np.ndarray,
    cache_dir: Path = cache_features.DEFAULT_CACHE_DIR,
    X_val_masked: np.ndarray | None = None,
    val_indic_mask: np.ndarray | None = None,
    xgb_params: dict[str, Any] | None = None,
    sample_weight_profile: str = "uniform",
    skip_five_seed: bool = False,
) -> dict[str, Any]:
    X_tr, y_tr, aug_meta = get_augmented_train_arrays(strength, cache_dir=cache_dir, seed=42)
    resolved_params = dict(XGB_08_PARAMS)
    if xgb_params:
        resolved_params.update(xgb_params)
    sw = build_sample_weights(y_tr, sample_weight_profile, n_orig=aug_meta.get("n_orig"))

    t0 = time.perf_counter()
    clf = XGBClassifier(random_state=42, **resolved_params)
    if sw is not None:
        clf.fit(X_tr, y_tr, sample_weight=sw)
    else:
        clf.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0

    yp_tr = np.asarray(np.argmax(clf.predict_proba(X_tr), axis=1), dtype=np.int8)
    tr_f1 = float(f1_score(y_tr, yp_tr, average="macro"))

    t_p0 = time.perf_counter()
    val_probs = clf.predict_proba(X_val)
    yp_va = np.asarray(np.argmax(val_probs, axis=1), dtype=np.int8)
    pred_ms_1k = (time.perf_counter() - t_p0) * 1000.0 / (len(X_val) / 1000.0)

    overall = _compute_metrics_block(y_val, yp_va, val_probs)
    ind_m = sources_val == "synthetic_indic"
    real_m = np.isin(sources_val, list(build_dataset.REAL_SOURCES))
    ind_block = _compute_metrics_block(y_val[ind_m], yp_va[ind_m], val_probs[ind_m])
    real_block = _compute_metrics_block(y_val[real_m], yp_va[real_m], val_probs[real_m])

    masked_block: dict[str, Any] | None = None
    if X_val_masked is not None and val_indic_mask is not None and np.sum(val_indic_mask) > 0:
        m_probs = clf.predict_proba(X_val_masked[val_indic_mask])
        m_pred = np.asarray(np.argmax(m_probs, axis=1), dtype=np.int8)
        masked_block = _compute_metrics_block(y_val[val_indic_mask], m_pred, m_probs)

    # Known-token spot check (Phase 5.2 verification)
    spot_pws = ["Rohit@2010", "Belagavi@2005", "Mekhala", "R0h1t@55558989", "Mekhala_8xQ!4kZ9#mP2"]
    X_spot = np.asarray([features.extract(pw) for pw in spot_pws], dtype=np.float32)
    spot_probs = clf.predict_proba(X_spot)
    spot_checks = {
        pw: {
            "tier": cache_features.TIER_ORDER[int(np.argmax(spot_probs[i]))],
            "probs": [round(float(x), 4) for x in spot_probs[i]],
        }
        for i, pw in enumerate(spot_pws)
    }

    rep = classification_report(
        y_val, yp_va, target_names=list(cache_features.TIER_ORDER), output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_val, yp_va, labels=[0, 1, 2, 3]).tolist()
    size_b, n_trees, n_nodes = _estimate_compact_export_bytes(clf)

    seed_f1s = []
    if not skip_five_seed:
        for s in range(1, 6):
            cs = XGBClassifier(random_state=s, **resolved_params)
            cs.fit(X_tr, y_tr)
            yps = np.asarray(np.argmax(cs.predict_proba(X_val), axis=1), dtype=np.int8)
            seed_f1s.append(float(f1_score(y_val, yps, average="macro")))

    return {
        "strength": strength,
        "params": {k: v for k, v in resolved_params.items() if k != "n_jobs"},
        "sample_weight_profile": sample_weight_profile,
        "aug_meta": aug_meta,
        "fit_s": round(fit_s, 2),
        "pred_ms_1k": round(pred_ms_1k, 4),
        "train_macro_f1": tr_f1,
        "overfit_gap": tr_f1 - overall["macro_f1"],
        "val_all": overall,
        "val_synthetic_indic": ind_block,
        "val_real_leak": real_block,
        "val_masked_indic": masked_block,
        "known_token_spot_checks": spot_checks,
        "per_tier": {t: rep[t] for t in cache_features.TIER_ORDER},
        "confusion_matrix": cm,
        "five_seed_val_macro_f1": {
            "mean": float(np.mean(seed_f1s)) if seed_f1s else overall["macro_f1"],
            "std": float(np.std(seed_f1s)) if seed_f1s else 0.0,
            "runs": [round(v, 4) for v in seed_f1s],
        },
        "trees": n_trees,
        "nodes": n_nodes,
        "approx_export_bytes": size_b,
    }


def apply_preregistered_rule(res_2x: dict[str, Any], res_3x: dict[str, Any]) -> dict[str, Any]:
    """Use 3x UNLESS (val macro-F1 < 0.91) OR (real-leak F1 > 0.005 below 2x) OR (val OCR > 0.8%)."""
    f1_3x = res_3x["val_all"]["macro_f1"]
    rl_3x = res_3x["val_real_leak"]["macro_f1"]
    rl_2x = res_2x["val_real_leak"]["macro_f1"]
    ocr_3x = res_3x["val_all"]["ocr"]

    cond1_f1_low = f1_3x < 0.91
    cond2_real_drop = (rl_2x - rl_3x) > 0.005
    cond3_ocr_high = ocr_3x > 0.008

    chosen = "2x" if (cond1_f1_low or cond2_real_drop or cond3_ocr_high) else "3x"
    return {
        "chosen_strength": chosen,
        "checks": {
            "val_macro_f1_lt_0.91": {"triggered": cond1_f1_low, "value": round(f1_3x, 6)},
            "real_leak_f1_drop_gt_0.005": {
                "triggered": cond2_real_drop,
                "rl_2x": round(rl_2x, 6),
                "rl_3x": round(rl_3x, 6),
                "diff_2x_minus_3x": round(rl_2x - rl_3x, 6),
            },
            "val_ocr_gt_0.008": {"triggered": cond3_ocr_high, "value": round(ocr_3x, 6)},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep 0x..3x token-dropout and D11 XGBoost tuning on val.")
    parser.add_argument("--cache-dir", type=Path, default=cache_features.DEFAULT_CACHE_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--force-aug", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    fc = cache_features.load_feature_cache(cache_dir=args.cache_dir)
    build_augmented_copies(cache_dir=args.cache_dir, seed=42, force=args.force_aug)
    X_val, y_val, sources_val = fc["X_val"], fc["y_val"], fc["sources_val"]
    X_val_masked, _, val_indic_mask = build_val_masked_matrix(
        cache_dir=args.cache_dir, seed=42, force=args.force_aug
    )

    strength_results: dict[str, Any] = {}
    for st in ("0x", "1x", "2x", "3x"):
        strength_results[st] = evaluate_strength(
            st,
            X_val,
            y_val,
            sources_val,
            cache_dir=args.cache_dir,
            X_val_masked=X_val_masked,
            val_indic_mask=val_indic_mask,
        )

    rule_out = apply_preregistered_rule(strength_results["2x"], strength_results["3x"])
    chosen_strength = rule_out["chosen_strength"]
    # Also verify known-token Rohit@2010 stays Weak on chosen strength
    if strength_results[chosen_strength]["known_token_spot_checks"]["Rohit@2010"]["tier"] != "Weak":
        for fallback in ("2x", "1x", "0x"):
            if strength_results[fallback]["known_token_spot_checks"]["Rohit@2010"]["tier"] == "Weak":
                chosen_strength = fallback
                rule_out["chosen_strength"] = fallback
                rule_out["spot_check_override"] = True
                break

    print("=== TOKEN-DROPOUT SWEEP (0x / 1x / 2x / 3x) ===")
    for st in ("0x", "1x", "2x", "3x"):
        r = strength_results[st]
        va = r["val_all"]
        vi = r["val_synthetic_indic"]
        vm = r["val_masked_indic"] or {}
        vr = r["val_real_leak"]
        fs = r["five_seed_val_macro_f1"]
        print(
            f"[{st}] Ntr={r['aug_meta']['n_total']} | valF1={va['macro_f1']:.4f} (5s={fs['mean']:.4f}+/-{fs['std']:.4f}) "
            f"| logloss={va.get('log_loss', 0):.4f} | UOR={va['uor']*100:.2f}% | OCR={va['ocr']*100:.2f}% "
            f"| MaskedIndF1={vm.get('macro_f1', 0):.4f} MaskedUOR={vm.get('uor', 0)*100:.2f}% "
            f"| IndF1={vi['macro_f1']:.4f} | RealF1={vr['macro_f1']:.4f} | MS_acc={va.get('borderline_mod_strong_acc', 0):.4f} "
            f"| bytes~{r['approx_export_bytes']}"
        )
        print("  Known-token checks:", {k: v["tier"] for k, v in r["known_token_spot_checks"].items()})

    print(f"\nPre-registered rule outcome: CHOSEN={chosen_strength} | checks={json.dumps(rule_out['checks'])}")

    # Phase C: Tune XGBoost + sample weighting within D11 caps (max_depth <= 12, n_estimators <= 60, min_child_weight >= 10)
    print(f"\n=== PHASE C HYPERPARAMETER & CALIBRATION TUNING ON {chosen_strength} (D11 CAPS) ===")
    candidate_configs: list[tuple[dict[str, Any], str]] = [
        ({"n_estimators": 60, "max_depth": 10, "learning_rate": 0.1, "min_child_weight": 10, "reg_lambda": 1.0, "subsample": 0.8, "colsample_bytree": 0.8}, "uniform"),
        ({"n_estimators": 60, "max_depth": 10, "learning_rate": 0.15, "min_child_weight": 10, "reg_lambda": 1.0, "subsample": 0.8, "colsample_bytree": 0.8}, "uniform"),
        ({"n_estimators": 60, "max_depth": 11, "learning_rate": 0.1, "min_child_weight": 10, "reg_lambda": 2.0, "subsample": 0.8, "colsample_bytree": 0.8}, "uniform"),
        ({"n_estimators": 60, "max_depth": 12, "learning_rate": 0.1, "min_child_weight": 10, "reg_lambda": 2.0, "subsample": 0.8, "colsample_bytree": 0.8}, "uniform"),
        ({"n_estimators": 60, "max_depth": 12, "learning_rate": 0.1, "min_child_weight": 15, "reg_lambda": 2.0, "subsample": 0.8, "colsample_bytree": 0.8}, "uniform"),
        ({"n_estimators": 60, "max_depth": 11, "learning_rate": 0.12, "min_child_weight": 10, "reg_lambda": 1.5, "subsample": 0.85, "colsample_bytree": 0.85}, "boost_weak_strong"),
        ({"n_estimators": 60, "max_depth": 12, "learning_rate": 0.12, "min_child_weight": 12, "reg_lambda": 2.0, "subsample": 0.85, "colsample_bytree": 0.85}, "boost_weak_strong"),
        ({"n_estimators": 60, "max_depth": 11, "learning_rate": 0.12, "min_child_weight": 10, "reg_lambda": 1.5, "subsample": 0.85, "colsample_bytree": 0.85}, "boost_masked_ws"),
        ({"n_estimators": 60, "max_depth": 12, "learning_rate": 0.12, "min_child_weight": 12, "reg_lambda": 2.0, "subsample": 0.85, "colsample_bytree": 0.85}, "boost_masked_ws"),
        ({"n_estimators": 60, "max_depth": 10, "learning_rate": 0.15, "min_child_weight": 10, "reg_lambda": 2.0, "subsample": 0.85, "colsample_bytree": 0.85}, "boost_strong"),
        ({"n_estimators": 60, "max_depth": 12, "learning_rate": 0.1, "min_child_weight": 10, "reg_lambda": 5.0, "subsample": 0.8, "colsample_bytree": 0.8}, "boost_masked_ws"),
        ({"n_estimators": 60, "max_depth": 10, "learning_rate": 0.12, "min_child_weight": 15, "reg_lambda": 1.5, "subsample": 0.85, "colsample_bytree": 0.85}, "boost_masked_ws"),
    ]
    tuned_runs: list[dict[str, Any]] = []
    for idx, (hp, sw_profile) in enumerate(candidate_configs, start=1):
        res = evaluate_strength(
            chosen_strength,
            X_val,
            y_val,
            sources_val,
            cache_dir=args.cache_dir,
            X_val_masked=X_val_masked,
            val_indic_mask=val_indic_mask,
            xgb_params=hp,
            sample_weight_profile=sw_profile,
            skip_five_seed=True,
        )
        res["config_id"] = f"TUNE_{idx:02d}"
        va = res["val_all"]
        vi = res["val_synthetic_indic"]
        vm = res["val_masked_indic"] or {}
        joint = (
            0.55 * va["macro_f1"]
            + 0.45 * vm.get("macro_f1", 0.0)
            - 0.15 * vm.get("uor", 0.0)
            - 0.10 * vi.get("ocr", 0.0)
        )
        res["joint_score"] = round(float(joint), 6)
        in_budget = res["approx_export_bytes"] < 2_000_000 and hp["max_depth"] <= 12 and hp["n_estimators"] <= 60 and hp["min_child_weight"] >= 10
        known_ok = res["known_token_spot_checks"]["Rohit@2010"]["tier"] == "Weak"
        res["eligible"] = bool(in_budget and known_ok)
        tuned_runs.append(res)
        print(
            f"  [TUNE_{idx:02d}] d={hp['max_depth']} ne={hp['n_estimators']} lr={hp['learning_rate']} mcw={hp['min_child_weight']} l2={hp['reg_lambda']} sw={sw_profile} "
            f"| valF1={va['macro_f1']:.4f} | MaskedF1={vm.get('macro_f1', 0):.4f} MaskedUOR={vm.get('uor', 0)*100:.2f}% "
            f"| S->VS={vm.get('strong_to_vs', 0)*100:.1f}% | IndOCR={vi.get('ocr', 0)*100:.2f}% "
            f"| joint={res['joint_score']:.4f} | bytes={res['approx_export_bytes']} | ok={res['eligible']}"
        )

    eligible_runs = [r for r in tuned_runs if r["eligible"]]
    winner = max(
        eligible_runs,
        key=lambda r: (
            round(r["joint_score"], 6),
            round(r["val_all"]["macro_f1"], 6),
            -r["val_all"]["uor"],
            -r["val_all"].get("log_loss", 1.0),
        ),
    )
    print(
        f"\nWINNING CONFIG: {winner['config_id']} sw={winner['sample_weight_profile']} "
        f"params={winner['params']} joint={winner['joint_score']:.6f} "
        f"val_macro_f1={winner['val_all']['macro_f1']:.6f} "
        f"masked_macro_f1={(winner['val_masked_indic'] or {}).get('macro_f1', 0):.6f} "
        f"bytes={winner['approx_export_bytes']}"
    )

    payload = {
        "schema_version": "2.0",
        "results": strength_results,
        "selection_rule": rule_out,
        "hyperparam_tuning": {
            "strength": chosen_strength,
            "candidates": tuned_runs,
            "winner": winner,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
