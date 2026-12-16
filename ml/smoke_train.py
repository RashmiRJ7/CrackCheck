"""First end-to-end RF smoke test (Day 1, Member 2). Does NOT export shared/model.json or touch test sets."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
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


def _load_splits(
    csv_path: Path, seed: int
) -> tuple[list[str], list[str], list[str], list[str]]:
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


def run_smoke_test(csv_path: Path, seed: int) -> None:
    lex = features.load_lexicon()
    if not lex["indic"] and not lex["common"]:
        print(
            "WARNING: shared/lexicon.json has empty 'indic' and 'common' sets "
            "(placeholder lexicon); all IndicLexicon and CommonTokens features will be 0.0."
        )

    x_train_pw, y_train, x_val_pw, y_val = _load_splits(csv_path, seed)

    print("1. Row counts per tier:")
    train_counts = {t: sum(1 for y in y_train if y == t) for t in TIER_ORDER}
    val_counts = {t: sum(1 for y in y_val if y == t) for t in TIER_ORDER}
    print(f"   train (total={len(y_train)}): {train_counts}")
    print(f"   val   (total={len(y_val)}): {val_counts}")

    X_train = _extract_matrix(x_train_pw)
    X_val = _extract_matrix(x_val_pw)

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
    rf.fit(X_train, y_train)

    train_pred = rf.predict(X_train)
    val_pred = rf.predict(X_val)
    train_f1 = f1_score(y_train, train_pred, labels=TIER_ORDER, average="macro", zero_division=0)
    val_f1 = f1_score(y_val, val_pred, labels=TIER_ORDER, average="macro", zero_division=0)

    print(f"\n3. RandomForest macro-F1 (val): {val_f1:.4f}")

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
    sorted_groups = sorted(group_totals.items(), key=lambda item: (-item[1], item[0]))
    print("\n7. Importance summed per feature group:")
    for group_name, total in sorted_groups:
        print(f"   {group_name:<18s}: {total:.6f}")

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
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    args = parser.parse_args()
    run_smoke_test(args.csv, args.seed)


if __name__ == "__main__":
    main()
