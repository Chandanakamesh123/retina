"""Image quality gate: focus, illumination, field of view (numpy only)."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class QualityReport:
    sharpness: float
    brightness: float
    fov_ratio: float
    passed: bool
    reasons: list = field(default_factory=list)


def _gray(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float64)
    if img.ndim == 2:
        return img
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def assess_quality(img, min_sharpness=15.0, brightness_range=(40, 200),
                   min_fov_ratio=0.5, fov_threshold=10) -> QualityReport:
    g = _gray(img)
    fov = g > fov_threshold
    fov_ratio = float(fov.mean())
    brightness = float(g[fov].mean()) if fov.any() else 0.0

    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1]
           + g[1:-1, :-2] + g[1:-1, 2:])
    interior = (fov[1:-1, 1:-1] & fov[:-2, 1:-1] & fov[2:, 1:-1]
                & fov[1:-1, :-2] & fov[1:-1, 2:])
    sharpness = float(lap[interior].var()) if interior.any() else 0.0

    reasons = []
    if sharpness < min_sharpness:
        reasons.append("blurry / out of focus")
    if not (brightness_range[0] <= brightness <= brightness_range[1]):
        reasons.append("poor illumination")
    if fov_ratio < min_fov_ratio:
        reasons.append("fundus field of view too small")
    return QualityReport(sharpness, brightness, fov_ratio, not reasons, reasons)
