from fastapi import FastAPI
from pydantic import BaseModel,EmailStr
import joblib
import numpy as np
#LOADING MODEL
model = joblib.load("model.pkl")

#CUSTOMER CHURN PREDICTION API
app=FastAPI()
#HOME API
@app.get('/')
async def get_home():
    return {"message":"WELCOME TO CUSTOMER CHURN PREDICTION API"}
#CREATING A BASE MODEL
class Customer(BaseModel):
    id:int
    Age: int
    Tenure: int
    Usage_Frequency: int
    Support_Calls: int
    Payment_Delay: int
    Subscription_Type: int
    Contract_Length: int
    Total_Spend: float
    Last_Interaction: int
#POSTING API
@app.post('/create_prediction')
async def create(customer:Customer):
    features = np.array([[
        customer.id,
        customer.Age,
        customer.Tenure,
        customer.Usage_Frequency,
        customer.Support_Calls,
        customer.Payment_Delay,
        customer.Subscription_Type,
        customer.Contract_Length,
        customer.Total_Spend,
        customer.Last_Interaction
    ]])

    prediction = model.predict(features)
    return {
        "prediction":int(prediction[0])
    }