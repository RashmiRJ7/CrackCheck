"""Sample, deduplicate, leak-filter, oracle-label (zxcvbn + lexicon_full.json), and create seeded train/val/test splits.

Owner: Member 1
Inputs: data/raw/*, data/lexicon_full.json | Outputs: data/processed/*, shared/lexicon.json, data/test_manifest.json
Docs: docs/07-data-and-evaluation.md, docs/06-decisions.md (D1-D6, D15)
"""
