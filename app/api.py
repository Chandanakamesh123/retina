"""FastAPI service. Run: uvicorn app.api:app --reload  (from repo root)."""
import io, os, sys
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.quality.gate import assess_quality

app = FastAPI(title="RetinaVision-X")


@app.post("/quality")
async def quality(file: UploadFile):
    img = np.array(Image.open(io.BytesIO(await file.read())).convert("RGB"))
    r = assess_quality(img)
    return {"passed": r.passed, "sharpness": r.sharpness, "brightness": r.brightness,
            "fov_ratio": r.fov_ratio, "reasons": r.reasons}
# TODO: add /predict once trained ensemble weights and conformal quantiles are saved.
