import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

model = joblib.load("student_model.pkl")

class Student(BaseModel):
    hours: float

@app.get("/")
def home():
    return {"message": "Student Score API is running"}

@app.post("/predict")
def predict(student: Student):
    data = pd.DataFrame(
        [[student.hours]],
        columns=["Hours"]
    )

    prediction = model.predict(data)

    return {
        "predicted_score": float(prediction[0])
    }