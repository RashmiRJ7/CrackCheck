"""Train and tune LR, Decision Tree, Random Forest, and XGBoost on validation only; export winner to shared/model.json and generate golden tests.

Owner: Member 2
Inputs: data/processed/ train & val splits, ml/features.py | Outputs: shared/model.json (< 3 MB), shared/golden_tests.json (~300 cases)
Docs: docs/07-data-and-evaluation.md, docs/08-contracts.md (Sections 3, 6), docs/06-decisions.md (D6, D11, D12)
"""
