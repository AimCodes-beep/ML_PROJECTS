from fastapi import FastAPI,Path,Query
from pydantic import BaseModel,EmailStr,Field
import numpy as np
from typing import Annotated
import pandas as pd
#IMPORTING MODEL
import joblib
model=joblib.load('linmodel.pkl')
app=FastAPI(title="Housing Price Prediction API")
@app.get('/home')
async def home():
    return {"messsage":"WELCOME TO HOUSING PRICE PREDICTION API"}
#MODEL
class house(BaseModel):
    area:int=Field(gt=0)
    bedrooms:int=Field(lte=5)
    bathrooms:int=Field(lte=4)
    stories:int=Field(lte=4)
    mainroad:int=Field(lt=2)
    guestroom:int=Field(lt=2)
    basement:int=Field(lt=2)
    hotwaterheating:int=Field(lt=2)  #APPLYING LIMIT FOR ENCODED VARIABLES
    airconditioning:int=Field(lt=2)
    parking:int=Field(lt=2)
    prefarea:int=Field(lt=2)
    furnishingstatus:float=Field(lte=3.0)
@app.post("/predict")
async def predict_price(data: house):
    input_data = pd.DataFrame([{
        "area": data.area,
        "bedrooms": data.bedrooms,
        "bathrooms": data.bathrooms,
        "stories": data.stories,
        "mainroad": data.mainroad,
        "guestroom": data.guestroom,
        "basement": data.basement,
        "hotwaterheating": data.hotwaterheating,
        "airconditioning": data.airconditioning,
        "parking": data.parking,
        "prefarea": data.prefarea,
        "furnishingstatus": data.furnishingstatus
    }])

    
    prediction = model.predict(input_data)
    
    return {"predicted_price": prediction[0]}



