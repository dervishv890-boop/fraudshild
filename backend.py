import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

app = FastAPI(title="Fraud Detection API")

# Load models at startup
try:
    model = joblib.load("fraud_decisiontree.pkl")
    scaler = joblib.load("fraud_scale.pkl")
    
    # Fix the scikit-learn version mismatch bug for classes_ and n_classes_
    if isinstance(getattr(model, 'classes_', None), list):
        model.classes_ = np.array(model.classes_)
    if isinstance(getattr(model, 'n_classes_', None), list):
        model.n_classes_ = np.array(model.n_classes_)
        
    print("Models loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")
    model = None
    scaler = None

class FraudRequest(BaseModel):
    cc_num: int
    category: int
    amt: float
    gender: int
    zip: int
    states: int
    minutes_trans: float

@app.post("/predict")
def predict(request: FraudRequest):
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Models are not loaded.")
    
    try:
        # Create a dataframe ensuring exact order matching training data:
        # ['cc_num', 'category', 'amt', 'gender', 'zip', 'states', 'minutes trans']
        df = pd.DataFrame([{
            "cc_num": request.cc_num,
            "category": request.category,
            "amt": request.amt,
            "gender": request.gender,
            "zip": request.zip,
            "states": request.states,
            "minutes trans": request.minutes_trans
        }])
        
        # Scale "minutes trans"
        df["minutes trans"] = scaler.transform(df[["minutes trans"]])
        
        # Make prediction
        pred = model.predict(df)
        proba = model.predict_proba(df)
        
        return {
            "prediction": int(pred[0]),
            "probability": proba[0].tolist(),
            "fraud_probability": float(proba[0][1]) if len(proba[0]) > 1 else float(proba[0][0])
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}
