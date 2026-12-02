# Model selection (currently gated)

No final model selection is currently valid. Historical notes conflict between pathological recall and mean ROC-AUC, and the official project criterion/fold procedure has not been verified. Do not rank candidates, tune thresholds, or promote a final model until the authoritative metric and train-only validation/OOF method are confirmed.

Test folds are reserved for the final frozen evaluation and must not participate in tuning or selection. Candidate runs must record exact candidate IDs and identical hyperparameter dictionaries before metrics can be compared across folds.

Notebook 08 and `services/audio-engine/src/train_canonical.py` currently produce a clearly marked, unselected candidate only. See [the canonical contract and gates](feature-contract-26.md).
