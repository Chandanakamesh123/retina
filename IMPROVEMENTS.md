# Old version vs RetinaVision-X: improvements, reasons and expected impact

| Area | Old version | New version | Why | Expected impact (to be verified) |
|---|---|---|---|---|
| Uncertainty | Single MC-Dropout score | Aleatoric + epistemic split | One number cannot tell a bad image from an unfamiliar disease | Right action per case; fewer unnecessary referrals |
| Referral rule | Arbitrary threshold | Conformal prediction (per-class risk weighting) | Hand-picked thresholds have no guarantee | Coverage guarantee; stricter for sight-threatening disease |
| Triage | Refer / don't refer | 4 tiers | Binary output ignores urgency and image problems | Urgent cases prioritised |
| Image quality | Not checked | Quality gate | Poor images cause false results | Fewer wrong predictions on bad images |
| Explanation check | Visual only | Deletion/insertion AUC, pointing game, instability | Looking reasonable is not evidence | Measurable explanation trust |
| Calibration | Not reported | ECE + temperature scaling | Confidence should match accuracy | Trustworthy probabilities |
| Unknown inputs | Forced into a class | OOD energy score | Old models mislabel unseen inputs | Safer on unfamiliar images |
| Selective prediction | Accuracy only | Selective accuracy, risk-coverage | Shows accuracy on retained cases | Honest reliability picture |
| Backbone | CNN from scratch | RETFound + LoRA, focal loss | Pretrained retinal features, rare diseases | Better transfer with less data (needs training) |
| Report | None | Templated report from model outputs | Avoids invented content | Faster handoff |
| Evaluation | One dataset | External dataset, subgroups | Real-world generalisation | Credible claims (needs your data) |
| Deployment | Notebook | FastAPI + Streamlit | Usable demo | Demonstrable system |

Fill the results table in README.md from real runs before claiming any improvement.
