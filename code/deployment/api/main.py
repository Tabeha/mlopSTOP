# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import joblib
import numpy as np
import pandas as pd
import os

app = FastAPI(title="Anxiety Ridge Pipeline API")

MODEL_PATH = "/app/models/anxiety_ridge_pipeline.joblib"  
model = None
feature_names = []  

class PredictRequest(BaseModel):
    named_features: Optional[Dict[str, Any]] = None
    features: Optional[List[float]] = None

class PredictResponse(BaseModel):
    prediction: float

@app.on_event("startup")
def load_model_and_features():
    global model, feature_names
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model file not found at {MODEL_PATH} inside container")
    model = joblib.load(MODEL_PATH)
    try:
        preproc = model.named_steps.get("preproc", None)
        if preproc is not None:
            cols = []
            for name, transformer, cols_spec in preproc.transformers_:
                if isinstance(cols_spec, (list, tuple)):
                    if all(isinstance(c, str) for c in cols_spec):
                        cols.extend(list(cols_spec))
                    else:
                        pass
                else:
                    pass
            if cols:
                feature_names = cols
    except Exception:
        feature_names = []

    if not feature_names:
        if hasattr(model, "feature_names_in_"):
            feature_names = list(model.feature_names_in_)
        elif hasattr(model, "named_steps") and "model" in model.named_steps:
            m = model.named_steps["model"]
            if hasattr(m, "feature_names_in_"):
                feature_names = list(m.feature_names_in_)
    print("API started. Feature names discovered:", feature_names)

@app.get("/features")
def get_features():
    return {"feature_names": feature_names}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    if req.named_features:
        if not feature_names:
            X = pd.DataFrame([req.named_features])
        else:
            row = {fn: req.named_features.get(fn, None) for fn in feature_names}
            X = pd.DataFrame([row])
    elif req.features is not None:
        arr = np.array(req.features).reshape(1, -1)
        try:
            pred = model.predict(arr)
            return {"prediction": float(pred[0])}
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Ошибка при предсказании из списка features: {e}")
    else:
        raise HTTPException(status_code=400, detail="Предоставьте named_features (рекомендуется) или features")

    try:
        pred = model.predict(X)
        return {"prediction": float(np.asarray(pred).ravel()[0])}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during prediction: {e}")
