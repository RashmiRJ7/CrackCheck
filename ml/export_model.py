"""Retrain final XGB_08 model on 30 features + token-dropout augmentation and export shared/model.json.

Owner: Member 2
Inputs: data/processed/cache/features_cache.npz & features_meta.json, data/processed/models/train_final_summary.json
Outputs: shared/model.json (< 2,000,000 bytes working limit; < 3,000,000 bytes hard cap)
Docs: docs/08-contracts.md (Section 3), docs/06-decisions.md (D11, D12, D13, D17)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any
import numpy as np
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import cache_features, features, train_final

DEFAULT_MODEL_PATH = Path("shared/model.json")
SIZE_BUDGET_BYTES = 2_000_000
HARD_CAP_BYTES = 3_000_000
VAL_F1_TOLERANCE = 1e-4

BOOLEAN_FLAG_FEATURES: frozenset[str] = frozenset(
    {
        "ends_with_year",
        "has_year_anywhere",
        "word_plus_suffix",
        "capitalised_first_only",
        "norm_word_plus_suffix",
        "is_alpha_only",
        "has_indic_token",
        "has_common_token",
        "has_dob_pattern",
    }
)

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
    "random_state": 42,
    "n_jobs": -1,
}


def fmt_f32(val: float) -> float:
    """Format a float as its exact float32 value rounded to 9 significant digits."""
    return float(f"{float(np.float32(val)):.9g}")


def train_xgb_08(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: dict[str, Any] | None = None,
    sample_weight: np.ndarray | None = None,
) -> XGBClassifier:
    resolved = dict(XGB_08_PARAMS)
    if params:
        for k, v in params.items():
            if k in resolved:
                resolved[k] = v
    model = XGBClassifier(**resolved)
    if sample_weight is not None:
        model.fit(X_train, y_train, sample_weight=sample_weight)
    else:
        model.fit(X_train, y_train)
    return model


def compute_feature_groups_with_neutrals(X_train: np.ndarray) -> dict[str, dict[str, Any]]:
    """Compute training medians (0.0 for boolean flags) as neutral values per feature group."""
    medians = np.median(X_train, axis=0)
    groups: dict[str, dict[str, Any]] = {}
    for gname, indices in features.FEATURE_GROUPS.items():
        neutrals: list[float] = []
        for idx in indices:
            fname = features.FEATURE_NAMES[idx]
            val = 0.0 if fname in BOOLEAN_FLAG_FEATURES else float(medians[idx])
            neutrals.append(fmt_f32(val))
        groups[gname] = {
            "indices": list(indices),
            "neutral": neutrals,
        }
    return groups


def build_xgb_model_dict(
    model: XGBClassifier,
    X_train_orig: np.ndarray,
    cache_meta: dict[str, Any],
    val_macro_f1: float,
    aug_meta: dict[str, Any] | None = None,
    golden_cases_count: int = 300,
    xgb_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize XGBClassifier via save_model(format='json') using exact float32 precision."""
    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td) / "xgb_raw.json"
        model.save_model(tmp_path)
        raw = json.loads(tmp_path.read_text(encoding="utf-8"))

    lmp = raw["learner"]["learner_model_param"]
    gb = raw["learner"]["gradient_booster"]["model"]
    raw_base = lmp["base_score"]
    if isinstance(raw_base, str) and raw_base.startswith("["):
        base_vec = [fmt_f32(float(x)) for x in raw_base.strip("[]").split(",")]
    else:
        base_vec = [fmt_f32(float(raw_base))] * 4

    tree_info = [int(c) for c in gb["tree_info"]]
    sm_trees = gb["trees"]
    if len(tree_info) != len(sm_trees):
        raise ValueError(f"tree_info length ({len(tree_info)}) != trees length ({len(sm_trees)})")

    flat_trees: list[dict[str, Any]] = []
    for t in sm_trees:
        left = [int(x) for x in t["left_children"]]
        right = [int(x) for x in t["right_children"]]
        si = t["split_indices"]
        sc = t["split_conditions"]
        feat = [int(si[i]) if left[i] != -1 else -1 for i in range(len(left))]
        thresh = [fmt_f32(sc[i]) if left[i] != -1 else 0 for i in range(len(left))]
        leaf = [fmt_f32(sc[i]) if left[i] == -1 else 0.0 for i in range(len(left))]
        flat_trees.append(
            {
                "left": left,
                "right": right,
                "feat": feat,
                "thresh": thresh,
                "leaf": leaf,
            }
        )

    hashes = cache_meta.get("hashes") or {}
    return {
        "schema_version": "1.0",
        "model_type": "xgboost",
        "split_operator": "<",
        "classes": list(cache_features.TIER_ORDER),
        "n_classes": 4,
        "feature_names": list(features.FEATURE_NAMES),
        "feature_groups": compute_feature_groups_with_neutrals(X_train_orig),
        "scaler": None,
        "base_score": base_vec,
        "tree_info": tree_info,
        "trees": flat_trees,
        "tie_break": "lowest_index",
        "training_meta": {
            "seed": 42,
            "features_spec_version": features.FEATURE_SPEC_VERSION,
            "params": {
                k: (xgb_params[k] if xgb_params and k in xgb_params else XGB_08_PARAMS[k])
                for k in (
                    "n_estimators",
                    "max_depth",
                    "learning_rate",
                    "min_child_weight",
                    "reg_lambda",
                    "subsample",
                    "colsample_bytree",
                    "tree_method",
                    "objective",
                )
            },
            "augmentation": aug_meta or {"strength": "0x"},
            "val_macro_f1": round(float(val_macro_f1), 6),
            "train_sha256": hashes.get("train.csv", ""),
            "val_sha256": hashes.get("val.csv", ""),
            "lexicon_sha256": hashes.get("shared/lexicon.json", ""),
            "dict_ranks_sha256": hashes.get("shared/dict_ranks.json", ""),
            "indic_trigrams_sha256": hashes.get("shared/indic_trigrams.json", ""),
            "features_py_sha256": hashes.get("ml/features.py", ""),
        },
        "golden_tests_ref": {
            "path": "shared/golden_tests.json",
            "tolerance": 1e-6,
            "n_cases": int(golden_cases_count),
        },
    }


def predict_proba_from_exported(model_dict: dict[str, Any], fv_list: list[float]) -> list[float]:
    """Pure-Python inference reading ONLY the exported model.json structure (float32 compare)."""
    n_classes = int(model_dict["n_classes"])
    margins = [float(b) for b in model_dict["base_score"]]
    tree_info = model_dict["tree_info"]
    trees = model_dict["trees"]
    fv = [float(np.float32(v)) for v in fv_list]

    for t_idx, tree in enumerate(trees):
        cls_idx = int(tree_info[t_idx])
        left = tree["left"]
        right = tree["right"]
        feat = tree["feat"]
        thresh = tree["thresh"]
        leaf = tree["leaf"]
        nid = 0
        while left[nid] != -1:
            th_f32 = float(np.float32(thresh[nid]))
            if fv[feat[nid]] < th_f32:
                nid = left[nid]
            else:
                nid = right[nid]
        margins[cls_idx] += float(leaf[nid])

    m_max = max(margins)
    exps = [math.exp(m - m_max) for m in margins]
    total = sum(exps)
    return [e / total for e in exps]


def _is_placeholder_model(path: Path) -> bool:
    if not path.exists():
        return True
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return str(data.get("schema_version") or "").startswith("0.0.0") or data.get("model_type") is None


def run_export(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    out_path: Path = args.out
    if out_path.exists() and not _is_placeholder_model(out_path) and not args.force:
        print(
            f"ABORT: {out_path} already contains a non-placeholder exported model. "
            "Pass --force to overwrite.",
            file=sys.stderr,
        )
        return 1

    cache = cache_features.load_feature_cache(cache_dir=args.cache_dir)
    X_train_orig: np.ndarray = cache["X_train"]
    X_val: np.ndarray = cache["X_val"]
    y_val: np.ndarray = cache["y_val"]

    summary_path: Path = args.summary
    expected_val_f1: float | None = None
    strength: str | None = args.strength
    chosen_params: dict[str, Any] | None = None
    sample_weight_profile = "uniform"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        tuning_winner = (summary.get("hyperparam_tuning") or {}).get("winner")
        if tuning_winner and args.strength is None:
            strength = str(tuning_winner["strength"])
            chosen_params = dict(tuning_winner["params"])
            sample_weight_profile = str(tuning_winner.get("sample_weight_profile") or "uniform")
            expected_val_f1 = float(tuning_winner["val_all"]["macro_f1"])
        else:
            if strength is None:
                strength = summary["selection_rule"]["chosen_strength"]
            expected_val_f1 = float(summary["results"][strength]["val_all"]["macro_f1"])
    if strength is None:
        strength = "2x"

    X_train_aug, y_train_aug, aug_meta = train_final.get_augmented_train_arrays(
        strength, cache_dir=args.cache_dir, seed=42
    )
    sw = train_final.build_sample_weights(
        y_train_aug, sample_weight_profile, n_orig=aug_meta.get("n_orig")
    )
    model = train_xgb_08(X_train_aug, y_train_aug, params=chosen_params, sample_weight=sw)
    val_lib_probs = model.predict_proba(X_val)
    val_lib_pred = np.argmax(val_lib_probs, axis=1)
    val_f1 = float(f1_score(y_val, val_lib_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0))
    print(
        f"Retrained XGBoost ({strength} aug, sw={sample_weight_profile}, n={len(y_train_aug)}, "
        f"params={chosen_params or XGB_08_PARAMS}): val macro-F1 = {val_f1:.6f}"
    )

    if expected_val_f1 is not None and abs(val_f1 - expected_val_f1) > VAL_F1_TOLERANCE:
        print(
            f"ABORT: val macro-F1 {val_f1:.6f} differs from summary {expected_val_f1:.6f} "
            f"by > {VAL_F1_TOLERANCE}.",
            file=sys.stderr,
        )
        return 1

    model_dict = build_xgb_model_dict(
        model, X_train_orig, cache["meta"], val_f1, aug_meta=aug_meta, xgb_params=chosen_params
    )

    # Full-val agreement check (pure-Python exported predictor vs live XGBoost library)
    flips = 0
    max_prob_diff = 0.0
    for idx in range(len(X_val)):
        exp_probs = predict_proba_from_exported(model_dict, X_val[idx].tolist())
        exp_tier = int(np.argmax(exp_probs))
        if exp_tier != int(val_lib_pred[idx]):
            flips += 1
        diff = max(abs(float(val_lib_probs[idx][c]) - exp_probs[c]) for c in range(4))
        if diff > max_prob_diff:
            max_prob_diff = diff
    print(
        f"Full-val exported vs library parity ({len(X_val)} rows): "
        f"flips={flips}, max_prob_diff={max_prob_diff:.3e}"
    )
    if flips != 0:
        print(f"ABORT: {flips} prediction flip(s) on val.", file=sys.stderr)
        return 1

    raw_bytes = json.dumps(model_dict, separators=(",", ":")).encode("utf-8")
    if len(raw_bytes) >= SIZE_BUDGET_BYTES:
        print(
            f"ABORT: exported model size {len(raw_bytes)} bytes >= budget {SIZE_BUDGET_BYTES} (hard cap {HARD_CAP_BYTES}).",
            file=sys.stderr,
        )
        return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw_bytes + b"\n")
    written_sha = cache_features.sha256_file(out_path)

    print(
        f"Exported {out_path}: {len(raw_bytes) + 1} bytes ({(len(raw_bytes) + 1) / (1024*1024):.3f} MB), "
        f"sha256={written_sha}"
    )
    print(f"training_meta hashes: {json.dumps(model_dict['training_meta'], indent=2)}")
    print(f"feature_groups neutrals: {json.dumps(model_dict['feature_groups'])}")
    print(f"Elapsed: {time.perf_counter() - t0:.2f}s")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Export winning XGB_08 model to shared/model.json.")
    parser.add_argument("--cache-dir", type=Path, default=cache_features.DEFAULT_CACHE_DIR)
    parser.add_argument("--summary", type=Path, default=train_final.DEFAULT_SUMMARY_PATH)
    parser.add_argument("--strength", choices=["0x", "1x", "2x", "3x"], default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--force", action="store_true", help="Overwrite existing exported model.json.")
    args = parser.parse_args()
    raise SystemExit(run_export(args))


if __name__ == "__main__":
    main()
