# Experiments

1. **Baseline**: reproduce the old version (CNN + Grad-CAM + MC-Dropout). Save predictions to `baseline.npz`.
2. Add each component in turn (RETFound, ensemble, conformal, quality gate, lesion explanations) and save predictions after each step.
3. Run `python experiments/evaluate.py <file>.npz --name "<variant>"` and paste the row into the README ablation table.
4. Final run: train on some datasets, calibrate conformal on a held-out split, test on a **dataset never seen in training**.
