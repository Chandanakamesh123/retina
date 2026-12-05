"""Templated report built ONLY from model outputs (no free-text generation)."""


def generate_report(tier, reason, quality, probs, class_names,
                    aleatoric, epistemic, prediction_set, top_k=3):
    ranked = sorted(zip(class_names, probs), key=lambda t: -t[1])[:top_k]
    lines = [
        "RETINAVISION-X SCREENING REPORT",
        f"Recommended action : {tier.value}",
        f"Reason             : {reason}",
        "",
        f"Image quality      : {'PASS' if quality.passed else 'FAIL'} "
        f"(sharpness {quality.sharpness:.1f}, brightness {quality.brightness:.0f}, "
        f"FOV {quality.fov_ratio:.2f})",
    ]
    if quality.reasons:
        lines.append("Quality issues     : " + ", ".join(quality.reasons))
    lines += [
        "Conformal set      : {" + ", ".join(c for c, f in zip(class_names, prediction_set) if f) + "}",
        "Top predictions    : " + "; ".join(f"{c} {p:.2f}" for c, p in ranked),
        f"Uncertainty        : aleatoric {aleatoric:.2f}, epistemic {epistemic:.2f}",
        "",
        "Automated screening aid. Not a diagnosis: a clinician must confirm.",
    ]
    return "\n".join(lines)
