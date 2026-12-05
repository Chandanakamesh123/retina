"""Four-tier triage driven by quality, uncertainty type and conformal sets."""
from enum import Enum


class Tier(str, Enum):
    URGENT = "Urgent referral"
    ROUTINE = "Routine referral"
    RECAPTURE = "Re-capture image"
    RESCREEN = "Rescreen in 12 months"


def triage(quality_passed, aleatoric, epistemic, pred_set, class_names,
           urgent_classes, normal_class,
           aleatoric_thr=0.35, epistemic_thr=0.15):
    """pred_set: boolean vector over classes (conformal prediction set)."""
    in_set = {c for c, f in zip(class_names, pred_set) if f}
    # 1) Data problem (aleatoric / failed quality): fix the image, do not guess.
    if (not quality_passed) or aleatoric > aleatoric_thr:
        return Tier.RECAPTURE, "image quality / data noise too high"
    # 2) Any sight-threatening class in the set: refer urgently (safety first).
    if in_set & set(urgent_classes):
        return Tier.URGENT, "sight-threatening condition cannot be excluded"
    # 3) Set is exactly {normal} and the ensemble agrees: rescreen.
    if in_set == {normal_class} and epistemic <= epistemic_thr:
        return Tier.RESCREEN, "confidently normal"
    # 4) Everything else: specialist review.
    return Tier.ROUTINE, "ambiguous or unfamiliar pattern, or non-urgent disease"
