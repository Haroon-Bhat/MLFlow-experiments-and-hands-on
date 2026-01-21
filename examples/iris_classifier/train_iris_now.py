"""
STANDALONE Iris training - NO import issues, registers model instantly.
"""
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pandas as pd
import numpy as np

# MLflow setup
mlflow.set_experiment("iris_classifier")
mlflow.set_tracking_uri("http://localhost:5000")

print("🚀 Training Iris model...")

# Load Iris data (no external dependencies)
iris = load_iris()
X = pd.DataFrame(iris.data, columns=['sepal_length', 'sepal_width', 'petal_length', 'petal_width'])
y = iris.target

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train model
model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Accuracy: {accuracy:.3f}")

# Log & REGISTER model
with mlflow.start_run(run_name="iris-production-model"):
    mlflow.log_param("model_type", "RandomForestClassifier")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("accuracy", accuracy)
    
    # REGISTER as Iris_Classifier_Model
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        registered_model_name="Iris_Classifier_Model",
        input_example=X_train.iloc[:3].to_dict()
    )
    
    print("✅ Iris_Classifier_Model REGISTERED!")
    print("✅ Restart FastAPI → Real model auto-loaded!")
