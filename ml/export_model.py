"""Retrain winning XGB_08 model from feature cache and export shared/model.json.

Owner: Member 2
Inputs: data/processed/cache/features_cache.npz & features_meta.json
Outputs: shared/model.json (< 3,000,000 bytes)
Docs: docs/08-contracts.md (Section 3), docs/06-decisions.md (D11, D12)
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

from ml import cache_features, features

DEFAULT_MODEL_PATH = Path("shared/model.json")
SIZE_BUDGET_BYTES = 3_000_000
EXPECTED_VAL_F1 = 0.8315
VAL_F1_TOLERANCE = 0.001

BOOLEAN_FLAG_FEATURES: frozenset[str] = frozenset(
    {
        "ends_with_year",
        "has_year_anywhere",
        "word_plus_suffix",
        "capitalised_first_only",
        "has_indic_token",
        "has_common_token",
    }
)

XGB_08_PARAMS: dict[str, Any] = {
    "n_estimators": 60,
    "max_depth": 10,
    "learning_rate": 0.1,
    "min_child_weight": 10,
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


def train_xgb_08(X_train: np.ndarray, y_train: np.ndarray) -> XGBClassifier:
    model = XGBClassifier(**XGB_08_PARAMS)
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
    X_train: np.ndarray,
    cache_meta: dict[str, Any],
    val_macro_f1: float,
    golden_cases_count: int = 300,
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
        "feature_groups": compute_feature_groups_with_neutrals(X_train),
        "scaler": None,
        "base_score": base_vec,
        "tree_info": tree_info,
        "trees": flat_trees,
        "tie_break": "lowest_index",
        "training_meta": {
            "seed": 42,
            "params": {
                k: XGB_08_PARAMS[k]
                for k in (
                    "n_estimators",
                    "max_depth",
                    "learning_rate",
                    "min_child_weight",
                    "subsample",
                    "colsample_bytree",
                    "tree_method",
                    "objective",
                )
            },
            "val_macro_f1": round(float(val_macro_f1), 6),
            "train_sha256": hashes.get("train.csv", ""),
            "val_sha256": hashes.get("val.csv", ""),
            "lexicon_sha256": hashes.get("shared/lexicon.json", ""),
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
    X_train: np.ndarray = cache["X_train"]
    y_train: np.ndarray = cache["y_train"]
    X_val: np.ndarray = cache["X_val"]
    y_val: np.ndarray = cache["y_val"]

    model = train_xgb_08(X_train, y_train)
    val_pred = model.predict(X_val)
    val_f1 = float(f1_score(y_val, val_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0))
    print(f"Retrained XGB_08: val macro-F1 = {val_f1:.6f} (expected ~{EXPECTED_VAL_F1:.4f})")

    if abs(val_f1 - EXPECTED_VAL_F1) > VAL_F1_TOLERANCE:
        print(
            f"ABORT: val macro-F1 {val_f1:.6f} differs from {EXPECTED_VAL_F1:.4f} "
            f"by > {VAL_F1_TOLERANCE}.",
            file=sys.stderr,
        )
        return 1

    model_dict = build_xgb_model_dict(model, X_train, cache["meta"], val_f1)
    raw_bytes = json.dumps(model_dict, separators=(",", ":")).encode("utf-8")
    if len(raw_bytes) >= SIZE_BUDGET_BYTES:
        print(
            f"ABORT: exported model size {len(raw_bytes)} bytes >= budget {SIZE_BUDGET_BYTES}.",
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
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--force", action="store_true", help="Overwrite existing exported model.json.")
    args = parser.parse_args()
    raise SystemExit(run_export(args))


if __name__ == "__main__":
    main()
