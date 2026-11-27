import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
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
