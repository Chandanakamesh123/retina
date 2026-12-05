# retina
# RetinaVision-X

![tests](https://github.com/Chandanakamesh123/retinavision-x/actions/workflows/ci.yml/badge.svg)

Quality-aware, uncertainty-decomposing, conformally-guaranteed multi-disease retinal screening with verified explanations.

## What is new compared with the old version

| Area | Old version | RetinaVision-X | Why | Status |
|---|---|---|---|---|
| Uncertainty | Single MC-Dropout score | Aleatoric + epistemic split (`src/uncertainty/decompose.py`) | Separates "bad image" from "unfamiliar disease" so each gets the right action | Implemented, tested |
| Referral rule | Arbitrary threshold | Split conformal prediction, risk-weighted per class (`src/conformal/`) | Statistical coverage guarantee; stricter for sight-threatening classes | Implemented, tested |
| Triage | Refer / don't refer | 4 tiers: urgent, routine, re-capture, rescreen (`triage.py`) | Reflects urgency and image problems | Implemented, tested |
| Image quality | Not checked | Quality gate: focus, illumination, FOV (`src/quality/`) | Poor images are a main cause of false results | Implemented (thresholds need tuning on EyeQ) |
| Explanation check | Visual only | Deletion/insertion AUC, pointing game, ensemble explanation instability (`src/explain/`) | Measures whether explanations are faithful | Metrics implemented; saliency generation TODO |
| Calibration | Not reported | ECE + temperature scaling | Confidence should match accuracy | Implemented, tested |
| Unknown inputs | Forced into a class | Energy-based OOD score (`ood.py`) | Flags non-target diseases / non-fundus images | Implemented (needs OOD eval data) |
| Selective prediction | Accuracy only | Selective accuracy, risk-coverage curve | Accuracy on the cases the system keeps | Implemented, tested |
| Backbone | CNN from scratch | RETFound ViT-L + LoRA, focal loss (`src/models/`) | Pretrained retinal features, rare-disease handling | Code written, **not trained/verified** |
| Report | None | Templated report from model outputs only (`src/report/`) | No hallucinated content | Implemented |
| Evaluation | One dataset | External held-out dataset, subgroup results | Real-world generalisation | **TODO: needs your data and training** |
| Deployment | Notebook | FastAPI + Streamlit demo (`app/`) | Usable demo | Quality endpoint works; `/predict` TODO |

Honest status: the uncertainty, conformal, triage, quality, calibration and faithfulness modules are working and unit-tested on synthetic data. Model training, real-data results, and the external validation are still to be done. Do not claim performance numbers until the table below is filled from real runs.

## Results (fill from real experiments)

| Variant | AUROC (external) | ECE | Selective acc @ 80% | Coverage | Faithfulness |
|---|---|---|---|---|---|
| Old baseline | | | | | |
| + RETFound/LoRA | | | | | |
| + Ensemble uncertainty | | | | | |
| + Conformal triage | | | | | |
| + Quality gate | | | | | |
| + Verified explanations | | | | | |

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q
python experiments/evaluate.py preds.npz --name "+ Conformal triage"
uvicorn app.api:app --reload
streamlit run app/streamlit_app.py
```

## Roadmap

1. Reproduce the old baseline and save predictions.
2. Train the RETFound+LoRA ensemble (5 seeds) on the training datasets.
3. Calibrate temperature and conformal quantiles on a held-out calibration split.
4. Tune quality-gate and triage thresholds on validation data.
5. Generate saliency maps (e.g., Grad-CAM per member) and score faithfulness against IDRiD/DDR masks.
6. Evaluate on an external dataset; report subgroups; fill the results table.
