<div align="center">



![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

</div>

---

## 📌 Project Overview

This is a **complete end-to-end Machine Learning project** that predicts whether a customer will churn (leave a subscription service) using the **K-Nearest Neighbors (KNN) classification algorithm**. The trained model is deployed as a **live REST API using FastAPI**, accepting customer data and returning churn predictions in real time.

---

## 🧠 Problem Statement

Customer churn is one of the most costly problems for subscription-based businesses. Identifying customers who are likely to leave — before they actually do — allows businesses to take proactive action such as offering discounts, improving support, or personalising outreach.

> *"Given a customer's profile and behaviour data, will this customer churn — yes or no?"*

---

## 📊 Dataset Features

The model is trained on a customer churn dataset containing the following features:

| Feature | Description |
|---|---|
| `Age` | Customer's age |
| `Tenure` | Number of months the customer has been subscribed |
| `Usage_Frequency` | How often the customer uses the service |
| `Support_Calls` | Number of support calls made |
| `Payment_Delay` | Number of days payments were delayed |
| `Subscription_Type` | Type of subscription plan (encoded) |
| `Contract_Length` | Length of the customer's contract |
| `Total_Spend` | Total amount spent by the customer |
| `Last_Interaction` | Days since the customer last interacted |

**Target:** `1` = Customer will churn, `0` = Customer will stay

---

## 🔄 Project Workflow

```
Raw Dataset (CSV)
      │
      ▼
Data Cleaning & Preprocessing (notebook.ipynb)
      │
      ▼
Exploratory Data Analysis (EDA)
      │
      ▼
KNN Model Training & Evaluation
      │
      ▼
Model Serialization → model.pkl (joblib)
      │
      ▼
FastAPI REST API (main.py)
      │
      ▼
POST /create_prediction → Churn Prediction (0 or 1)
```

---

## 🌐 API Endpoints

### `GET /`
Returns a welcome message confirming the API is live.
```json
{ "message": "WELCOME TO CUSTOMER CHURN PREDICTION API" }
```

### `POST /create_prediction`
Accepts customer data as JSON and returns a churn prediction.

**Request Body:**
```json
{
  "id": 101,
  "Age": 35,
  "Tenure": 24,
  "Usage_Frequency": 15,
  "Support_Calls": 3,
  "Payment_Delay": 5,
  "Subscription_Type": 2,
  "Contract_Length": 12,
  "Total_Spend": 850.00,
  "Last_Interaction": 10
}
```

**Response:**
```json
{ "prediction": 1 }
```
> `1` = Customer will churn &nbsp;|&nbsp; `0` = Customer will stay

---

## 🚀 How to Run Locally

**1. Clone the repository**
```bash
git clone https://github.com/AimCodes-beep/ML_PROJECTS.git
cd ML_PROJECTS
```

**2. Install dependencies**
```bash
pip install fastapi uvicorn scikit-learn pandas numpy joblib
```

**3. Run the API**
```bash
uvicorn main:app --reload
```

**4. Open in browser**
```
http://127.0.0.1:8000        → Welcome message
http://127.0.0.1:8000/docs   → Interactive Swagger UI (test the API here!)
http://127.0.0.1:8000/redoc  → ReDoc API Documentation
```

---

## 🛠️ Tech Stack

| Tool | Role |
|---|---|
| **Python** | Core programming language |
| **Pandas & NumPy** | Data manipulation and preprocessing |
| **Scikit-learn** | KNN classifier, model evaluation |
| **Joblib** | Model serialization / deserialization |
| **FastAPI** | REST API framework |
| **Uvicorn** | ASGI server |
| **Jupyter Notebook** | EDA and model training |

---

## 📁 File Structure

```
ML_PROJECTS/
│
├── notebook.ipynb               # EDA, preprocessing, KNN training & evaluation
├── main.py                      # FastAPI app — prediction endpoint
├── fats.py                      # Additional ML experiments
├── Script.py                    # Supporting scripts
├── model.pkl                    # Trained KNN model (joblib)
├── linmodel.pkl                 # Linear model (additional experiment)
├── Housing.csv                  # Housing dataset (additional project)
├── Cleaned_Housing_Data.csv     # Cleaned housing data
├── customer_churn_dataset-testing-master.csv  # Churn dataset
└── README.md
```

---

## ✨ Key Highlights

- **True end-to-end ML project** — from raw CSV all the way to a live prediction API
- **Model served in real-time** — KNN model loaded at startup with `joblib`, zero reload needed per request
- **Pydantic validation** — all input fields are type-validated automatically before reaching the model
- **Auto-generated Swagger UI** — test the API directly at `/docs` without any extra setup
- **Two models included** — both a KNN classifier (`model.pkl`) and a linear model (`linmodel.pkl`) in the same repo

---

## 👩‍💻 Author

**Aiman Nisar** — Aspiring Data Scientist & ML Engineer

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat-square&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/aiman-nisar-a20790354)
[![GitHub](https://img.shields.io/badge/GitHub-AimCodes--beep-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/AimCodes-beep)

---

<div align="center">
<i>Built with 🤖 Scikit-learn + ⚡ FastAPI — Predicting churn before it happens.</i>
</div>

