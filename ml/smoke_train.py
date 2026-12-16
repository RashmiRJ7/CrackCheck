"""First end-to-end RF smoke test (Day 1, Member 2). Does NOT export shared/model.json or touch test sets."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import features

TIER_ORDER: list[str] = ["Weak", "Moderate", "Strong", "Very Strong"]


def _feature_to_group_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for group_name, indices in features.FEATURE_GROUPS.items():
        for idx in indices:
            mapping[features.FEATURE_NAMES[idx]] = group_name
    return mapping


def _read_password_tier_csv(csv_path: Path) -> tuple[list[str], list[str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or "password" not in reader.fieldnames or "tier" not in reader.fieldnames:
            raise ValueError(f"{csv_path} must contain 'password' and 'tier' columns.")
        passwords: list[str] = []
        tiers: list[str] = []
        for row in reader:
            passwords.append(row["password"])
            tiers.append(row["tier"])
    return passwords, tiers


def _load_splits(
    csv_path: Path,
    seed: int,
    train_path: Path | None = None,
    val_path: Path | None = None,
) -> tuple[list[str], list[str], list[str], list[str]]:
    if (train_path is None) != (val_path is None):
        raise ValueError("Provide both --train and --val together, or neither.")
    if train_path is not None and val_path is not None:
        x_train, y_train = _read_password_tier_csv(train_path)
        x_val, y_val = _read_password_tier_csv(val_path)
        return x_train, y_train, x_val, y_val
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or "password" not in reader.fieldnames or "tier" not in reader.fieldnames:
            raise ValueError("CSV must contain 'password' and 'tier' columns.")
        has_split = "split" in reader.fieldnames

        if has_split:
            x_train: list[str] = []
            y_train: list[str] = []
            x_val: list[str] = []
            y_val: list[str] = []
            for row in reader:
                split_name = (row.get("split") or "").strip().lower()
                if split_name == "train":
                    x_train.append(row["password"])
                    y_train.append(row["tier"])
                elif split_name == "val":
                    x_val.append(row["password"])
                    y_val.append(row["tier"])
            if not x_train or not x_val:
                raise ValueError("CSV 'split' column present, but train or val split is empty.")
            return x_train, y_train, x_val, y_val

        passwords: list[str] = []
        tiers: list[str] = []
        for row in reader:
            passwords.append(row["password"])
            tiers.append(row["tier"])

    x_train, x_val, y_train, y_val = train_test_split(
        passwords,
        tiers,
        test_size=0.2,
        stratify=tiers,
        random_state=seed,
    )
    return x_train, y_train, x_val, y_val


def _extract_matrix(passwords: list[str]) -> np.ndarray:
    rows = [features.extract(pw) for pw in passwords]
    return np.asarray(rows, dtype=np.float32)


def _format_confusion_matrix(cm: np.ndarray, labels: list[str]) -> str:
    col_w = max(11, *(len(lbl) for lbl in labels)) + 2
    header = " " * col_w + "".join(f"{lbl:>{col_w}}" for lbl in labels)
    lines = ["(rows = true, cols = predicted)", header]
    for i, lbl in enumerate(labels):
        row_cells = "".join(f"{int(cm[i, j]):>{col_w}d}" for j in range(len(labels)))
        lines.append(f"{lbl:<{col_w}}{row_cells}")
    return "\n".join(lines)


def run_smoke_test(
    csv_path: Path,
    seed: int,
    train_path: Path | None = None,
    val_path: Path | None = None,
    perm_sample: int = 5000,
) -> None:
    lex = features.load_lexicon()
    if not lex["indic"] and not lex["common"]:
        print(
            "WARNING: shared/lexicon.json has empty 'indic' and 'common' sets "
            "(placeholder lexicon); all IndicLexicon and CommonTokens features will be 0.0."
        )

    x_train_pw, y_train, x_val_pw, y_val = _load_splits(csv_path, seed, train_path, val_path)

    print("1. Row counts per tier:")
    train_counts = {t: sum(1 for y in y_train if y == t) for t in TIER_ORDER}
    val_counts = {t: sum(1 for y in y_val if y == t) for t in TIER_ORDER}
    print(f"   train (total={len(y_train)}): {train_counts}")
    print(f"   val   (total={len(y_val)}): {val_counts}")

    t_feat0 = time.perf_counter()
    X_train = _extract_matrix(x_train_pw)
    t_feat_train = time.perf_counter() - t_feat0
    t_feat1 = time.perf_counter()
    X_val = _extract_matrix(x_val_pw)
    t_feat_val = time.perf_counter() - t_feat1
    print(
        f"\n   Feature extraction time: train={t_feat_train:.2f}s, "
        f"val={t_feat_val:.2f}s, total={t_feat_train + t_feat_val:.2f}s"
    )

    dummy = DummyClassifier(strategy="most_frequent", random_state=seed)
    dummy.fit(X_train, y_train)
    dummy_val_pred = dummy.predict(X_val)
    dummy_val_f1 = f1_score(y_val, dummy_val_pred, labels=TIER_ORDER, average="macro", zero_division=0)
    print(f"\n2. Majority-class baseline macro-F1 (val): {dummy_val_f1:.4f}")

    rf = RandomForestClassifier(
        n_estimators=40,
        max_depth=12,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
    )
    t_fit0 = time.perf_counter()
    rf.fit(X_train, y_train)
    t_fit = time.perf_counter() - t_fit0

    train_pred = rf.predict(X_train)
    val_pred = rf.predict(X_val)
    train_f1 = f1_score(y_train, train_pred, labels=TIER_ORDER, average="macro", zero_division=0)
    val_f1 = f1_score(y_val, val_pred, labels=TIER_ORDER, average="macro", zero_division=0)
    val_acc = accuracy_score(y_val, val_pred)

    print(f"\n3. RandomForest (fit={t_fit:.2f}s): macro-F1 (val) = {val_f1:.4f} | accuracy (val) = {val_acc:.4f}")

    print("\n4. Classification report (val):")
    print(classification_report(y_val, val_pred, labels=TIER_ORDER, digits=4, zero_division=0))

    cm = confusion_matrix(y_val, val_pred, labels=TIER_ORDER)
    print("5. Confusion matrix (val):")
    print(_format_confusion_matrix(cm, TIER_ORDER))

    feat_to_group = _feature_to_group_map()
    importances = rf.feature_importances_
    ranked = sorted(
        zip(features.FEATURE_NAMES, importances),
        key=lambda item: (-float(item[1]), item[0]),
    )
    print("\n6. Top 10 features by feature_importances_:")
    for rank, (name, imp) in enumerate(ranked[:10], start=1):
        grp = feat_to_group[name]
        print(f"   {rank:2d}. {name:<26s} [{grp:<16s}] {float(imp):.6f}")

    group_totals: dict[str, float] = {}
    for group_name, indices in features.FEATURE_GROUPS.items():
        group_totals[group_name] = float(sum(importances[idx] for idx in indices))

    perm_group_totals: dict[str, float] = {g: 0.0 for g in features.FEATURE_GROUPS}
    if perm_sample > 0 and len(y_val) > 0:
        sample_n = min(perm_sample, len(y_val))
        rng = np.random.default_rng(seed)
        sample_idx = rng.choice(len(y_val), size=sample_n, replace=False) if sample_n < len(y_val) else np.arange(len(y_val))
        X_perm = X_val[sample_idx]
        y_perm = [y_val[i] for i in sample_idx]
        perm_res = permutation_importance(
            rf,
            X_perm,
            y_perm,
            scoring="f1_macro",
            n_repeats=5,
            random_state=seed,
            n_jobs=1,
        )
        for group_name, indices in features.FEATURE_GROUPS.items():
            perm_group_totals[group_name] = float(sum(perm_res.importances_mean[idx] for idx in indices))
        print(f"\n7. Importance summed per feature group (val perm sample={sample_n}, n_repeats=5):")
    else:
        print("\n7. Importance summed per feature group:")

    sorted_groups = sorted(
        features.FEATURE_GROUPS.keys(),
        key=lambda g: (-perm_group_totals[g], -group_totals[g], g),
    )
    print(f"   {'Group':<18s} | {'Permutation (F1 drop)':>21s} | {'RF Built-in':>12s}")
    print(f"   {'-'*18}-+-{'-'*21}-+-{'-'*12}")
    for group_name in sorted_groups:
        print(
            f"   {group_name:<18s} | {perm_group_totals[group_name]:>21.6f} | {group_totals[group_name]:>12.6f}"
        )

    print("\n8. Train vs Val macro-F1 (overfitting check):")
    print(f"   train macro-F1 = {train_f1:.4f} | val macro-F1 = {val_f1:.4f} | gap = {train_f1 - val_f1:+.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end RF smoke test (Day 1, Member 2).")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/processed/standin_10k.csv"),
        help="Input CSV with password,tier columns (default: data/processed/standin_10k.csv).",
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=None,
        help="Optional explicit training CSV path (must be paired with --val).",
    )
    parser.add_argument(
        "--val",
        type=Path,
        default=None,
        help="Optional explicit validation CSV path (must be paired with --train).",
    )
    parser.add_argument(
        "--perm-sample",
        type=int,
        default=5000,
        help="Validation subsample size for permutation importance (default: 5000).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    args = parser.parse_args()
    run_smoke_test(args.csv, args.seed, args.train, args.val, args.perm_sample)


if __name__ == "__main__":
    main()
