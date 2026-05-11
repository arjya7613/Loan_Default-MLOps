from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import os

# Initialize FastAPI
app = FastAPI(
    title="Loan Default Prediction API",
    description="Predicts loan default using ML pipeline",
    version="1.0"
)

# Load model (Pipeline)
MODEL_PATH = r"D:\OneDrive - Coforge Limited\Desktop\New folder\models\loan_default_model.pkl"
model = joblib.load(MODEL_PATH)


# INPUT SCHEMA 
class LoanInput(BaseModel):
    year: int
    loan_limit: str
    Gender: str
    approv_in_adv: str
    loan_type: str
    loan_purpose: str
    Credit_Worthiness: str
    open_credit: str
    business_or_commercial: str
    loan_amount: float
    rate_of_interest: float
    Interest_rate_spread: float
    Upfront_charges: float
    term: float
    Neg_ammortization: str
    interest_only: str
    lump_sum_payment: str
    property_value: float
    construction_type: str
    occupancy_type: str
    Secured_by: str
    total_units: str
    income: float
    credit_type: str
    Credit_Score: int
    co_applicant_credit_type: str   
    age: str
    submission_of_application: str
    LTV: float
    Region: str
    Security_Type: str
    dtir1: float


# HEALTH CHECK
@app.get("/")
def health_check():
    return {"status": "This API is running"}


# PREDICTION ENDPOINT
@app.post("/predict")
def predict_loan_status(data: LoanInput):
    try:
        # Convert request to dict
        input_dict = data.model_dump()

        # FIX COLUMN NAME MISMATCH 
        # Convert underscore → hyphen to match training
        column_mapping = {
            "co_applicant_credit_type": "co-applicant_credit_type"
        }

        for new_col, old_col in column_mapping.items():
            if new_col in input_dict:
                input_dict[old_col] = input_dict.pop(new_col)

        # Convert to DataFrame
        df_input = pd.DataFrame([input_dict])

        # Align column order EXACTLY with training
        expected_cols = model.named_steps['preprocess'].feature_names_in_

        for col in expected_cols:
            if col not in df_input.columns:
                df_input[col] = 0   

        df_input = df_input[expected_cols]  

        # MODEL PREDICTION
        raw_pred = int(model.predict(df_input)[0])
        prob = float(model.predict_proba(df_input)[0][1])
        
        # Threshold logic
        threshold = 0.5
        final_pred = 1 if prob > threshold else 0
        
        # Define risk 
        if prob < 0.3:
            risk = "Low"
        elif prob < 0.6:
            risk = "Medium"
        else:
            risk = "High"
        
        return {
    "prediction": "Default" if final_pred == 1 else "Non-Default",
    "raw_model_prediction": raw_pred,
    "default_probability": round(prob, 4),
    "threshold_used": threshold,
    "risk_level": risk   
}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))