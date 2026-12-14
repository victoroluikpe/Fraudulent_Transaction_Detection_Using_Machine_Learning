from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import mlflow
import mlflow.sklearn
import pandas as pd
import asyncio

from pathlib import Path
from starlette.concurrency import run_in_threadpool
from config.constant import csv_path

from src.pipeline.training_pipeline import TrainingPipeline

from src.pipeline.inference_pipeline import (
    load_historical_data,
    predict_transaction,
    engineer_feature,
    add_transaction_to_cache,
    calculate_amount_usd
)

from src.utility.model_loader import load_registered_model
from src.logger import configure_logger


logging = configure_logger()

app = FastAPI(title="Fraud Detection API")

model = None
historical_data = None

training_lock = asyncio.Lock()


@app.on_event("startup")
async def startup_event():
    global model, historical_data

    try:
        model = load_registered_model()
        logging.info("Model loaded successfully")
    except Exception as e:
        logging.error(f"Error occured while loading model: {e}")
        model = None

    try:
        historical_data = load_historical_data(csv_path)
        logging.info("Historical data successfully loaded")
    
    except Exception as e:
        logging.error(f"error occrred while loading historical dataset: {e}")
        historical_data = None


# API input schema
class TransactionDate(BaseModel):
    timestamp: str
    customer_id: str
    home_country: str
    source_currency: str
    dest_currency: str
    channel: str
    amount_src: float
    fee: float
    new_device: Optional[str] = "No"
    ip_country: str
    location_mismatch: Optional[str] = "No"
    ip_risk_score: float
    kyc_tier: str
    account_age_days: int
    device_trust_score: float
    risk_score_internal: float
    corridor_risk: float


# API response schema
class PredictionResponse(BaseModel):
    is_fraud: int
    fraud_probability: float
    txn_velocity_1h: Optional[int] = None
    txn_velocity_24h: Optional[int] = None
    velocity_spike: Optional[int] = None
    amount_usd: Optional[float] = None

# Prediction endpoint
@app.post("/predict", response_model=PredictionResponse)
async def preddict(transaction: TransactionDate):
    global model, historical_data


    current_model = model

    if current_model is None:
        raise HTTPException(
            status_code=500,
            detail="Model not loaded"
        )
    if historical_data is None:
        raise HTTPException(
            status_code=500,
            detail="Historical data has not been loaded"
        )
    try:
        input_data = transaction.dict()

        prediction, prediction_probability = predict_transaction(
            current_model,
            input_data
        )

        df = pd.DataFrame([input_data])
        df_engineered = engineer_feature(df)

        amount_usd = calculate_amount_usd(
            transaction.amount_src,
            transaction.source_currency
        )

        add_transaction_to_cache(
            transaction.customer_id,
            pd.to_datetime(transaction.timestamp),
            transaction.amount_src,
            amount_usd
        )

        return PredictionResponse(
            is_fraud=int(prediction),
            fraud_probability=float(prediction_probability),

            txn_velocity_1h=int(
                df_engineered.iloc[0]["txn_velocity_1h"]
            ) if "txn_velocity_1h" in df_engineered.columns else None,

            velocity_spike=int(
                df_engineered.iloc[0]["velocity_spike"]
            ) if "velocity_spike" in df_engineered.columns else None,

            amount_usd=float(
                df_engineered.iloc[0]["amount_usd"]
                          
            ) if"amount_usd" in df_engineered.columns else None
        
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        logging.error(f"prediction error: {e}")

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )


# Model training and automatic reloading endpoint
@app.post("/training")
async def train_model():
    global model


    if training_lock.locked():
        raise HTTPException(
            status_code=409,
            detail="Model training is already in progress"
        )
    async with training_lock:
        try:
            logging.info("Model retraining started")

            # Execute training pipeline
            training_result = await run_in_threadpool(
                TrainingPipeline().TrainModel
            )
            # Reload newly registered model
            new_model = await run_in_threadpool(
                load_registered_model
            )
            
            # Replace existng model
            model = new_model

            logging.error("New model successfully loaded")

            return {
                "status": "success",
                "message": "Model retrained and automaticaaly reloaded",
                "metrics": {
                    "accuracy": float(training_result[0]),
                    "f1_score": float(training_result[1]),
                    "recall": float(training_result[2]),
                    "precision": float(training_result[3])
                }
            }
        except Exception as e:
            logging.error(f"Model training or reloading failed: {e}")

            raise HTTPException(
                status_code=500,
                detail=str(e)
            )

# Health check endpoint
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "historical_data_loaded": historical_data is not None,
        "training_in_progress": training_lock.locked() 
    }

