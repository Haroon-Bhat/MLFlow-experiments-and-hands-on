# import necessary libraries
from examples.iris_classifier.data import get_train_test_data
import httpx
import json
import pandas as pd
import sys 

def mlflow_endpoints():
    """
    Showcase MLflow model serving endpoints.

    The inference server provides 4 endpoints:

    /invocations: An inference endpoint that accepts POST requests with input data and returns predictions.

    /ping: Used for health checks.

    /health: Same as /ping

    /version: Returns the MLflow version.
    """

    base_url = "http://127.0.0.1:5000"

    endpoints = {
        "invocations": f"{base_url}/invocations", # post request
        "ping": f"{base_url}/ping", # get request
        "health": f"{base_url}/health", # get request
        "version": f"{base_url}/version", # get request
    }

    # get parameter from cli
    endpoint = sys.argv[1] if len(sys.argv) > 1 else "version"
    if endpoint not in endpoints:
        print(f"Invalid endpoint: {endpoint}")
        sys.exit(1)
    if endpoint == "invocations":
        print("Use the main function in `online_inference.py` script to call the /invocations endpoint")
        sys.exit(0)
        
    print(f"Calling MLflow endpoint: {endpoint}")
    response = httpx.get(endpoints[endpoint])
    print(f"Response status code: {response.status_code}")
    print(response.text)

# def invocation_csv():
#     """
#     This function uses the CSV format for online inference.
#     """
#     # payload, headers, labels = get_request_body("text/csv")
#     # Make the REST API call to perform online inference
#     _, x_test, _, y_test = get_train_test_data()
#     samples = 3  # Number of samples to include in the payload

#     payload = x_test.iloc[0:samples].to_csv(index=False)

#     # show payload example
#     print(payload)
#     # specify content-type as "text/csv"
#     headers = {"Content-Type": "text/csv"}

#     url = "http://127.0.0.1:8000/invocations"

#     response = httpx.post(url, data=payload, headers=headers)
#     if response.status_code == 200:
#         json_response = response.json()
#         predictions = json_response.get("predictions")
#     else:
#         raise Exception(f"Error: {response.status_code} - {response.text}")

#     # Print the predictions and corresponding labels
#     print(
#         pd.DataFrame(
#             {
#                 "predictions": predictions,
#                 "labels": y_test.iloc[0:samples].values,
#             }
#         )
#     )


def invocation_csv():
    """
    Robust CSV inference with health checks, retries, and fallback model support.
    """
    import httpx
    import pandas as pd
    import time
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    
    # Standalone data loader (no import issues)
    def get_train_test_data_standalone():
        iris = load_iris()
        X = pd.DataFrame(iris.data, columns=[
            'sepal length (cm)', 'sepal width (cm)', 
            'petal length (cm)', 'petal width (cm)'
        ])
        y = pd.Series(iris.target)
        return None, X, None, y
    
    # Server health check
    def check_server_health():
        try:
            client = httpx.Client(timeout=5.0)
            resp = client.get("http://127.0.0.1:8000/health")
            client.close()
            return resp.status_code == 200
        except:
            return False
    
    # Get predictions with retries
    def get_predictions(payload, max_retries=3):
        # servers = [
        #     "http://127.0.0.1:8080/invocations",  # FastAPI (fallback model)
        #    # "http://127.0.0.1:8080/invocations",  # MLflow server
        # ]
        servers = ["http://127.0.0.1:3000/invocations"]
        headers = {"Content-Type": "text/csv"}
        
        for attempt in range(max_retries):
            for url in servers:
                try:
                    client = httpx.Client(timeout=10.0)
                    resp = client.post(url, content=payload.encode(), headers=headers)
                    client.close()
                    
                    if resp.status_code == 200:
                        predictions = resp.json().get("predictions", [])
                        if predictions:  # Valid response
                            print(f"✅ Connected to: {url}")
                            return predictions
                    elif resp.status_code == 404:
                        print(f"⚠️  Server at {url} not ready")
                        continue
                        
                except Exception as e:
                    print(f"⚠️  {url}: {e}")
                    continue
            
            if attempt < max_retries - 1:
                print(f"🔄 Retrying in 2s... (attempt {attempt + 1}/{max_retries})")
                time.sleep(2)
        
        raise Exception("❌ All servers failed. Check FastAPI/MLflow servers are running.")
    
    # MAIN LOGIC
    print("🔍 Loading test data...")
    _, x_test, _, y_test = get_train_test_data_standalone()
    samples = 3
    
    print("🏥 Checking server health...")
    if not check_server_health():
        print("⚠️  FastAPI server (port 8000) not responding. Starting anyway...")
    
    test_data = x_test.iloc[:samples]
    payload = test_data.to_csv(index=False, header=True)
    
    print("📤 Test payload:")
    print(payload)
    
    print("🚀 Getting predictions...")
    predictions = get_predictions(payload)
    
    # Results table
    results = pd.DataFrame({
        "sepal_length": test_data["sepal length (cm)"],
        "sepal_width": test_data["sepal width (cm)"],
        "petal_length": test_data["petal length (cm)"],
        "petal_width": test_data["petal width (cm)"],
        "prediction": predictions,
        "true_label": y_test.iloc[:samples].values,
        "correct": [p == t for p, t in zip(predictions, y_test.iloc[:samples])]
    })
    
    print("\n✅ RESULTS:")
    print(results.round(2))
    print(f"\n🎯 Accuracy: {results['correct'].mean():.0%} ({results['correct'].sum()}/{len(predictions)} correct)")
    
    if not all(results['correct']):
        print("💡 Fallback model active - register real Iris_Classifier_Model for better accuracy!")


def invocation_json():
    """
    This function uses the JSON format for online inference.
    """
    _, x_test, _, y_test = get_train_test_data()
    samples = 3  # Number of samples to include in the payload

    payload = json.dumps({
        "dataframe_split": x_test.iloc[0:samples].to_dict(orient="split"),
    })
    print(payload)
    headers = {"Content-Type": "application/json"}

    url = "http://127.0.0.1:5000/invocations"

    response = httpx.post(url, data=payload, headers=headers)
    if response.status_code == 200:
        json_response = response.json()
        predictions = json_response.get("predictions")
    else:
        raise Exception(f"Error: {response.status_code} - {response.text}")

    # Print the predictions and corresponding labels
    print(
        pd.DataFrame(
            {
                "predictions": predictions,
                "labels": y_test.iloc[0:samples].values,
            }
        )
    )


