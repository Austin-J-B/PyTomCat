# Profile appearance model artifacts

- `transfer_head.npz` is the union-excluded transfer model, fit on 130 cats with the 29 external cats excluded. It contains 29 trained readouts. External metrics in `profile_head_report.json` are tied to this artifact and to the external feature and manifest hashes recorded there.
- `appearance_head.npz` is the full 159-cat appearance head; it was not used for the external evaluation.
- `oof_cat_scores.csv` contains cat-group out-of-fold score rows. Fold counts and head-level metrics are documented in the report. A per-row fold-assignment export was not produced in the preserved cache.

All artifacts are research-only. Existing production configuration remains on its prior 20-output head and policy; these artifacts do not imply calibration, deployability, or supported English descriptions. SHA-256 values and file sizes are in `artifact_hashes.json`.
