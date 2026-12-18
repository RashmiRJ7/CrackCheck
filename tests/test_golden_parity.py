"""Python side of the ~300 golden parity tests against shared/model.json and shared/golden_tests.json.

Owner: Member 2
Inputs: shared/golden_tests.json, shared/model.json, shared/lexicon.json, ml/features.py
Outputs: pytest pass/fail
Docs: docs/08-contracts.md (Sections 3, 6), docs/06-decisions.md (D12)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pytest

from ml import cache_features, export_model, features, train_final

MODEL_PATH = Path("shared/model.json")
GOLDEN_PATH = Path("shared/golden_tests.json")
DEFAULT_TOLERANCE = 1e-6


def _argmax_lowest(probs: list[float]) -> int:
    best_i = 0
    best_p = probs[0]
    for i in range(1, len(probs)):
        if probs[i] > best_p:
            best_p = probs[i]
            best_i = i
    return best_i


def check_golden_parity_against_model(
    model_path: Path = MODEL_PATH,
    golden_path: Path = GOLDEN_PATH,
) -> tuple[int, float]:
    """Verify ml/features.py + pure-Python model.json inference match golden_tests.json."""
    assert model_path.exists(), f"Missing exported model: {model_path}"
    assert golden_path.exists(), f"Missing golden tests: {golden_path}"

    model_dict = json.loads(model_path.read_text(encoding="utf-8"))
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    tol = float(golden.get("tolerance", DEFAULT_TOLERANCE))
    cases = golden.get("cases") or []
    assert len(cases) >= 250, f"Expected ~300 golden cases, found {len(cases)}."
    assert model_dict.get("feature_names") == features.FEATURE_NAMES, (
        "Model feature_names mismatch with ml/features.py."
    )

    lex = features.load_lexicon()
    dict_ranks = features.load_dict_ranks()
    indic_trigrams = features.load_indic_trigrams()
    classes = list(model_dict["classes"])
    max_prob_diff = 0.0

    for case in cases:
        cid = case["id"]
        pw = case["password"]
        exp_feats = case["features"]
        exp_probs = case["expected_probabilities"]
        exp_tier = case["expected_ml_tier"]

        got_feats = features.extract(
            pw, lexicon=lex, dict_ranks=dict_ranks, indic_trigrams=indic_trigrams
        )
        assert len(got_feats) == len(exp_feats) == len(features.FEATURE_NAMES) == 38, (
            f"{cid}: feature length mismatch."
        )
        for f_idx, (gf, ef) in enumerate(zip(got_feats, exp_feats)):
            assert abs(gf - ef) <= tol, (
                f"{cid} feature[{f_idx}] ({features.FEATURE_NAMES[f_idx]}) mismatch: "
                f"got={gf}, expected={ef}"
            )

        got_probs = export_model.predict_proba_from_exported(model_dict, got_feats)
        for c_idx, (gp, ep) in enumerate(zip(got_probs, exp_probs)):
            diff = abs(gp - ep)
            if diff > max_prob_diff:
                max_prob_diff = diff
            assert math.isfinite(gp) and diff <= tol, (
                f"{cid} class[{c_idx}] probability mismatch: got={gp}, expected={ep}, diff={diff}"
            )

        got_tier = classes[_argmax_lowest(got_probs)]
        assert got_tier == exp_tier, (
            f"{cid} tier mismatch: got={got_tier}, expected={exp_tier}, probs={got_probs}"
        )

    return len(cases), max_prob_diff


def test_python_golden_parity() -> None:
    """All ~300 golden cases match ml/features.py and pure-Python shared/model.json inference."""
    n_cases, max_diff = check_golden_parity_against_model()
    assert n_cases >= 250
    assert max_diff <= DEFAULT_TOLERANCE


def test_golden_matches_live_xgboost_library() -> None:
    """Live XGBoost library predictions on golden cases match shared/golden_tests.json."""
    try:
        cache = cache_features.load_feature_cache()
    except (FileNotFoundError, ValueError) as exc:
        pytest.skip(f"Feature cache unavailable for live XGBoost verification: {exc}")

    model_dict = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    tol = float(golden.get("tolerance", DEFAULT_TOLERANCE))
    classes = list(model_dict["classes"])
    cases = golden["cases"]

    meta = model_dict.get("training_meta") or {}
    strength = str((meta.get("augmentation") or {}).get("strength", "0x"))
    xgb_params = meta.get("params") or None
    X_tr_aug, y_tr_aug, _ = train_final.get_augmented_train_arrays(strength)
    xgb = export_model.train_xgb_08(X_tr_aug, y_tr_aug, params=xgb_params)
    X_gold = np.asarray([c["features"] for c in cases], dtype=np.float32)
    lib_probs = xgb.predict_proba(X_gold)

    max_diff = 0.0
    for idx, case in enumerate(cases):
        lp = [float(x) for x in lib_probs[idx]]
        ep = case["expected_probabilities"]
        for c_idx in range(4):
            diff = abs(lp[c_idx] - ep[c_idx])
            if diff > max_diff:
                max_diff = diff
            assert diff <= tol, (
                f"{case['id']} live XGBoost prob mismatch at class {c_idx}: "
                f"lib={lp[c_idx]}, golden={ep[c_idx]}, diff={diff}"
            )
        lib_tier = classes[_argmax_lowest(lp)]
        assert lib_tier == case["expected_ml_tier"], (
            f"{case['id']} live XGBoost tier mismatch: lib={lib_tier}, golden={case['expected_ml_tier']}"
        )


def test_negative_detects_mutated_threshold(tmp_path: Path) -> None:
    """Mutating one split threshold in a tmp model.json copy must fail parity."""
    model_dict = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    # Flip tree 0 root split threshold far outside range so all traversals shift
    model_dict["trees"][0]["thresh"][0] = -9999.0
    model_dict["trees"][1]["thresh"][0] = -9999.0
    bad_model_path = tmp_path / "model.json"
    bad_model_path.write_text(json.dumps(model_dict), encoding="utf-8")

    with pytest.raises(AssertionError, match="mismatch"):
        check_golden_parity_against_model(model_path=bad_model_path, golden_path=GOLDEN_PATH)
