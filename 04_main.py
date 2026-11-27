import io
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
    
app = FastAPI()

model = joblib.load("house_model.joblib")
features = joblib.load("house_features.joblib")


# class HousingFeatures(BaseModel):
#     MedInc: float = Field(..., gt=0, description="Median income in block group")
#     HouseAge: float = Field(..., ge=0, description="Median house age in block group")
#     AveRooms: float = Field(..., gt=0, description="Average number of rooms per household")
#     AveBedrms: float = Field(..., gt=0, description="Average number of bedrooms per household")
#     Population: float = Field(..., gt=0, description="Block group population")
#     AveOccup: float = Field(..., gt=0, description="Average number of household members")
#     Latitude: float = Field(..., ge=-90, le=90, description="Latitude coordinate")
#     Longitude: float = Field(..., ge=-180, le=180, description="Longitude coordinate")


class HouseFeatures(BaseModel):
    MedInc: float = Field(gt=0, description="Median income of block group")
    HouseAge: float = Field(ge=0, description="Average age of houses in block group")
    AveRooms: float = Field(gt=0, description="Average number of rooms per household")
    AveBedrms: float = Field(gt=0, description="Average number of bedrooms per household")
    Population: float = Field(gt=0, description="Total population of block group")
    AveOccup: float = Field(gt=0, description="Average number of people per household")
    Latitude: float = Field(ge=32, le=42, description="Latitude coordinate in California")
    Longitude: float = Field(ge=-125, le=-114, description="Longitude coordinate in California")
    
    

@app.get("/")
def home():
    return {
        "message": "California house prediction api",
        "status": "running",
        "endpoint": "send POST request to /predict",
    }
    
        
@app.get("/health")
def health():
    return {
        "status": "running",
        "model": "RandomForestRegressor",
        "features": features,
        "avg_error": "$39,000",
    }


@app.post("/predict")
def predict(house: HouseFeatures):
    try:
        input_data = pd.DataFrame([{
            "MedInc": house.MedInc,
            "HouseAge": house.HouseAge,
            "AveRooms": house.AveRooms,
            "AveBedrms": house.AveBedrms,
            "Population": house.Population,
            "AveOccup": house.AveOccup,
            "Latitude": house.Latitude,
            "Longitude": house.Longitude,
        }])
        
        predicted = model.predict(input_data)[0]
        price_usd = predicted * 100000
        
        return {
            "predicted_price": f"${price_usd:,.0f}",
            "predicted_price_short": f"${predicted:.2f} hundred thousand",
            "confidence_range": f"${price_usd - 39000:,.0f} to ${price_usd + 39000:,.0f}",
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error occurred while making prediction: {str(e)}")
    
    
    
    
@app.post("/predict-file")
async def predict_file(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only .csv files are supported.",
        )

    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except pd.errors.EmptyDataError as exc:
        raise HTTPException(
            status_code=400,
            detail="The uploaded CSV file is empty or has no header.",
        ) from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid CSV.",
        ) from exc

    required_columns = features
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail=f"These columns are missing from your file: {missing_columns}",
        )

    if len(df) == 0:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    prediction_input = df[required_columns].apply(pd.to_numeric, errors="coerce")
    if prediction_input.isna().any().any():
        raise HTTPException(
            status_code=400,
            detail="Required feature columns must contain valid numeric values.",
        )

    try:
        predictions = model.predict(prediction_input)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Prediction input is invalid: {exc}",
        ) from exc

    df["predicted_price_usd"] = (predictions * 100000).round(0)
    output = df.to_csv(index=False)

    return StreamingResponse(
        io.StringIO(output),
        media_type="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=predictions.csv"
        },
    )