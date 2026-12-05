# Data (no raw data in this repo)

Obtain each dataset from its official page and respect its license.
Suggested use:
- Train/val: EyePACS, APTOS, ODIR, REFUGE
- Lesion masks (explanation faithfulness): IDRiD, DDR
- **External test (never used in training):** Messidor-2 or a dataset from a different camera
- Image quality labels (quality gate tuning): EyeQ

Put files under `data/raw/` (git-ignored) and keep split lists in `data/splits/`.
