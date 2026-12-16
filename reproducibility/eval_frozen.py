"""Step H Step 4: ONE-TIME frozen-test evaluation (ML-only) using exported shared/model.json.

Reads frozen test CSVs READ-ONLY, evaluates ONCE, and also computes majority/LR_09/RF_05
reference baselines (fit on train cache only, labelled 'reported, not used for selection').
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml import cache_features, export_model, features

TIER_ORDER = cache_features.TIER_ORDER
TIER_TO_ID = cache_features.TIER_TO_ID


def _prep_fast_model(model_dict: dict) -> dict:
    return {
        "n_classes": int(model_dict["n_classes"]),
        "classes": list(model_dict["classes"]),
        "base_score": [float(b) for b in model_dict["base_score"]],
        "tree_info": [int(c) for c in model_dict["tree_info"]],
        "trees": [
            {
                "left": t["left"],
                "right": t["right"],
                "feat": t["feat"],
                "thresh": [float(np.float32(th)) for th in t["thresh"]],
                "leaf": [float(lf) for lf in t["leaf"]],
            }
            for t in model_dict["trees"]
        ],
    }


def _predict_exported(model: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(X)
    nc = model["n_classes"]
    base = model["base_score"]
    trees = model["trees"]
    tinfo = model["tree_info"]
    probs = np.empty((n, nc), dtype=np.float64)

    for i in range(n):
        fv = [float(np.float32(v)) for v in X[i]]
        margins = list(base)
        for ti, tree in enumerate(trees):
            left = tree["left"]
            right = tree["right"]
            feat = tree["feat"]
            thresh = tree["thresh"]
            nid = 0
            while left[nid] != -1:
                if fv[feat[nid]] < thresh[nid]:
                    nid = left[nid]
                else:
                    nid = right[nid]
            margins[tinfo[ti]] += tree["leaf"][nid]
        mm = max(margins)
        exps = [math.exp(m - mm) for m in margins]
        s = sum(exps)
        probs[i] = [e / s for e in exps]

    return probs, np.argmax(probs, axis=1)


def _load_test_csv(path: Path, lex: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    feats_list: list[list[float]] = []
    tiers_list: list[int] = []
    families: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            feats_list.append(features.extract(row["password"], lexicon=lex))
            tiers_list.append(TIER_TO_ID[row["tier"]])
            families.append(row.get("pattern_family") or "")
    return (
        np.asarray(feats_list, dtype=np.float32),
        np.asarray(tiers_list, dtype=np.int8),
        families,
    )


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    macro_f1 = float(f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist()
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3],
        target_names=list(TIER_ORDER),
        output_dict=True,
        zero_division=0,
    )

    weak_mask = y_true == 0
    weak_n = int(np.sum(weak_mask))
    uor = float(np.mean(y_pred[weak_mask] >= 2)) if weak_n > 0 else None
    weak_pred_weak = float(np.mean(y_pred[weak_mask] == 0)) if weak_n > 0 else None
    weak_pred_mod = float(np.mean(y_pred[weak_mask] == 1)) if weak_n > 0 else None

    svs_mask = y_true >= 2
    svs_n = int(np.sum(svs_mask))
    ocr = float(np.mean(y_pred[svs_mask] == 0)) if svs_n > 0 else None

    over = float(np.mean(y_pred > y_true))
    under = float(np.mean(y_pred < y_true))
    return {
        "n": int(len(y_true)),
        "weak_n": weak_n,
        "strong_vs_n": svs_n,
        "macro_f1": macro_f1,
        "accuracy": acc,
        "uor": uor,
        "ocr": ocr,
        "overestimate": over,
        "underestimate": under,
        "weak_pred_weak": weak_pred_weak,
        "weak_pred_mod": weak_pred_mod,
        "per_tier": {t: report[t] for t in TIER_ORDER},
        "confusion_matrix": cm,
    }


def main() -> None:
    # Verify frozen manifest hashes first (abort on any mismatch)
    manifest = json.loads(Path("data/test_manifest.json").read_text(encoding="utf-8"))["sha256_hashes"]
    test_files = (
        ("test_general", Path("data/processed/test_general.csv")),
        ("test_freq_weak", Path("data/processed/test_freq_weak.csv")),
        ("test_indic_seen", Path("data/processed/test_indic_seen.csv")),
        ("test_indic_heldout", Path("data/processed/test_indic_heldout.csv")),
    )
    for _, p in test_files:
        assert cache_features.sha256_file(p) == manifest[p.name], f"Hash mismatch for {p}"
    print("[PRE-CHECK PASS] Frozen test hashes verified against data/test_manifest.json.")

    model_dict = json.loads(Path("shared/model.json").read_text(encoding="utf-8"))
    fast_model = _prep_fast_model(model_dict)
    lex = features.load_lexicon()
    cache = cache_features.load_feature_cache()
    X_train, y_train = cache["X_train"], cache["y_train"]

    # Train comparison baselines (fit on train.csv ONLY; reported, not used for selection)
    counts = np.bincount(y_train, minlength=4)
    maj_class = int(np.argmax(counts))
    print(f"Majority class in train: {TIER_ORDER[maj_class]} (count={counts[maj_class]}/{len(y_train)})")

    lr_09 = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=50.0, class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=42)),
    ])
    lr_09.fit(X_train, y_train)

    rf_05 = RandomForestClassifier(
        n_estimators=60, max_depth=12, min_samples_leaf=35, class_weight=None, max_features="sqrt",
        random_state=42, n_jobs=-1,
    )
    rf_05.fit(X_train, y_train)

    # Also fit live XGB_08 ONLY to confirm 2,000-row agreement with exported shared/model.json
    xgb_live = export_model.train_xgb_08(X_train, y_train)

    results: dict[str, dict] = {"note": "Ground-truth labels come from zxcvbn+lexicon_full; Indic sets are synthetic."}

    sample_for_live_X = []
    sample_for_live_exp_probs = []

    for split_name, path in test_files:
        X_te, y_te, families = _load_test_csv(path, lex)
        exp_probs, exp_pred = _predict_exported(fast_model, X_te)

        if split_name == "test_general":
            sample_for_live_X = X_te[:2000]
            sample_for_live_exp_probs = exp_probs[:2000]

        xgb_res = _eval_metrics(y_te, exp_pred)
        maj_pred = np.full(len(y_te), maj_class, dtype=np.int8)
        maj_res = _eval_metrics(y_te, maj_pred)
        lr_res = _eval_metrics(y_te, lr_09.predict(X_te))
        rf_res = _eval_metrics(y_te, rf_05.predict(X_te))

        per_family = {}
        if split_name in ("test_indic_seen", "test_indic_heldout"):
            fam_arr = np.asarray(families)
            for fam in sorted(set(families)):
                m = fam_arr == fam
                per_family[fam] = _eval_metrics(y_te[m], exp_pred[m])

        results[split_name] = {
            "XGB_08_exported": xgb_res,
            "majority_reported_only": maj_res,
            "LR_09_reported_only": lr_res,
            "RF_05_reported_only": rf_res,
            "per_pattern_family_xgb": per_family,
        }

        print(f"\n=== {split_name} (n={len(y_te)}) — XGB_08 (exported shared/model.json, ML-only) ===")
        uor_str = f"{100*xgb_res['uor']:.2f}%" if xgb_res["uor"] is not None else "N/A"
        ocr_str = f"{100*xgb_res['ocr']:.2f}%" if xgb_res["ocr"] is not None else "N/A"
        print(
            f"macro-F1={xgb_res['macro_f1']:.4f} | acc={xgb_res['accuracy']:.4f} | "
            f"UOR={uor_str} | OCR={ocr_str} | "
            f"Over={100*xgb_res['overestimate']:.2f}% | Under={100*xgb_res['underestimate']:.2f}%"
        )
        if split_name == "test_freq_weak":
            print(
                f"test_freq_weak breakdown: pred_Weak={100*xgb_res['weak_pred_weak']:.2f}%, "
                f"pred_Mod={100*xgb_res['weak_pred_mod']:.2f}%, pred_Strong/VS(UOR)={100*xgb_res['uor']:.2f}%"
            )
        print("Per-tier P / R / F1:")
        for t in TIER_ORDER:
            pt = xgb_res["per_tier"][t]
            if pt["support"] > 0:
                print(f"  {t:<12s}: P={pt['precision']:.4f} R={pt['recall']:.4f} F1={pt['f1-score']:.4f} (n={int(pt['support'])})")
        print("Confusion matrix (rows=true, cols=pred):")
        for i, t in enumerate(TIER_ORDER):
            print(f"  {t:<12s}: {xgb_res['confusion_matrix'][i]}")
        if per_family:
            print("Per pattern_family (XGB_08):")
            for fam, fm in per_family.items():
                fu = f"{100*fm['uor']:.2f}%" if fm["uor"] is not None else "N/A"
                print(f"  {fam:<25s} (n={fm['n']:3d}): F1={fm['macro_f1']:.4f}, UOR={fu}, Over={100*fm['overestimate']:.2f}%")

    # Confirm 2,000-row live library agreement
    live_probs_2k = xgb_live.predict_proba(sample_for_live_X)
    live_pred_2k = np.argmax(live_probs_2k, axis=1)
    exp_pred_2k = np.argmax(sample_for_live_exp_probs, axis=1)
    flips_2k = int(np.sum(live_pred_2k != exp_pred_2k))
    max_diff_2k = float(np.max(np.abs(live_probs_2k - sample_for_live_exp_probs)))
    results["live_library_check_2k"] = {"flips": flips_2k, "max_prob_diff": max_diff_2k}
    print(f"\n[LIVE CHECK] 2,000-row sample vs live XGBoost: flips={flips_2k}/2000, max_prob_diff={max_diff_2k:.3e}")

    # Seen vs held-out gap
    seen_m = results["test_indic_seen"]["XGB_08_exported"]
    held_m = results["test_indic_heldout"]["XGB_08_exported"]
    print(
        f"\nIndic Seen vs Held-out gap: macro-F1 {seen_m['macro_f1']:.4f} -> {held_m['macro_f1']:.4f} "
        f"(gap={seen_m['macro_f1'] - held_m['macro_f1']:+.4f}) | "
        f"UOR {100*seen_m['uor']:.2f}% -> {100*held_m['uor']:.2f}% "
        f"(gap={100*(held_m['uor'] - seen_m['uor']):+.2f} pp)"
    )

    # Comparison table
    print("\n=== FROZEN-TEST MODEL COMPARISON (LR/RF/Maj reported, not used for selection) ===")
    for split_name, _ in test_files:
        for label, key in [
            ("Majority", "majority_reported_only"),
            ("LR_09", "LR_09_reported_only"),
            ("RF_05", "RF_05_reported_only"),
            ("XGB_08 (winner)", "XGB_08_exported"),
        ]:
            m = results[split_name][key]
            uor_s = f"{100*m['uor']:.2f}%" if m["uor"] is not None else "N/A"
            ocr_s = f"{100*m['ocr']:.2f}%" if m["ocr"] is not None else "N/A"
            print(
                f"{split_name:<19s} | {label:<16s} | F1={m['macro_f1']:.4f} | Acc={m['accuracy']:.4f} | "
                f"UOR={uor_s:>7s} | OCR={ocr_s:>7s} | Over={100*m['overestimate']:>6.2f}% | Under={100*m['underestimate']:>6.2f}%"
            )

    Path("scratch/step_h_frozen_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("\nSaved full results -> scratch/step_h_frozen_results.json")


if __name__ == "__main__":
    main()
