from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np

app = FastAPI(title="Iris Classifier API")

class DummyIrisModel:
    """Fallback model - predicts based on petal length rules"""
    def predict(self, X):
        # Rule: petal_length < 2.5 → setosa(0), 2.5-5 → versicolor(1), >5 → virginica(2)
        predictions = np.zeros(len(X))
        predictions[(X['petal length (cm)'] > 2.5)] = 1
        predictions[(X['petal length (cm)'] > 5.0)] = 2
        return predictions.astype(int)

model = DummyIrisModel()
print("✅ Fallback model ready")

@app.post("/invocations")
async def predictions_csv(csv_data: str):
    """MLflow-compatible CSV endpoint"""
    df = pd.read_csv(pd.compat.StringIO(csv_data))
    predictions = model.predict(df)
    return {"predictions": predictions.tolist()}

@app.get("/health")
async def health():
    return {"status": "healthy"}

@app.get("/ping")
async def ping():
    return {"ping": "pong"}

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting FastAPI server on http://127.0.0.1:3000...")
    uvicorn.run(app, host="127.0.0.1", port=8080, log_level="info")