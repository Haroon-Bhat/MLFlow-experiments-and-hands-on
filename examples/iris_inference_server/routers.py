from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
import mlflow

#from iris_inference_server import AppState
from .state import app_state
# from examples.iris_inference_server.schemas import IrisRequest
# from examples.iris_inference_server.schemas import IrisResponse
# from examples.iris_inference_server.load_model import ModelLoader
from .schemas import IrisRequest
from .schemas import IrisResponse
from .load_model import ModelLoader

inference = APIRouter()


@inference.get("/health")
def health_check():
    return {"status": "healthy"}


@inference.get("/ping")
def ping():
    return {"status": "pong"}


@inference.get("/version")
def version():
    return {"version": mlflow.__version__}


# @inference.post("/invocations")
# def invocations(iris_request: IrisRequest) -> IrisResponse:
#     print("🔍 DEBUG: ModelLoader.get_model called")
#     features = iris_request.model_dump()
#     model = ModelLoader.get_model("Iris_Classifier_Model")
#     print(f"🔍 DEBUG: Model is {'LOADED ✅' if model else 'None ❌'}")
#     print(f"🔍 DEBUG: ModelLoader state: {getattr(ModelLoader, 'model', 'No model attr')}")
#     if model:
#         # Assuming the model has a predict method
#         features = iris_request.get_feature_values()
#         prediction = model.predict([features])
#         proba = model.predict_proba([features])
#         print("prediction:", prediction)
#         print("probability:", proba)
#         return IrisResponse(species=prediction[0], confidence=proba[0].max())
#     else:
#         return JSONResponse(content={"error": "Model not found."}, status_code=404)

# Update your endpoint to use app_state
# In routers.py:

# @inference.post("/invocations")
# async def invocations(iris_request: IrisRequest) -> IrisResponse:
#     model = app_state.model_loader.model  # Global access
#     if model:
#         features = iris_request.get_feature_values()
#         prediction = model.predict([features])
#         proba = model.predict_proba([features])
#         return IrisResponse(species=prediction[0][0], confidence=proba[0].max())
#     raise HTTPException(status_code=503, detail="Model unavailable")


# @inference.post("/invocations")
# async def invocations(iris_request):  # ✅ No type hints needed for now
#     """MLflow-compatible inference endpoint."""
    
#     try:
#         if not app_state.model_ready:
#             raise HTTPException(status_code=503, detail="Model unavailable")
        
#         # ✅ FIXED: Use app_state (lowercase instance)
#         model = app_state.model_loader.model
        
#         features = iris_request.get_feature_values()
#         prediction = model.predict([features])
#         proba = model.predict_proba([features])
        
#         return {
#             "prediction": prediction[0][0],
#             "confidence": proba[0].max(),
#             "probabilities": proba[0].tolist()
#         }
        
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


# @inference.post("/invocations", response_model=IrisResponse)
# async def invocations(iris_request: IrisRequest):
#     try:
#         model = app_state.model_loader.model
#         features = iris_request.get_feature_values()
        
#         pred = model.predict([features])[0][0]
#         proba_list = model.predict_proba([features])[0]
        
#         # ✅ Bulletproof confidence calculation
#         confidence = max(proba_list)
        
#         return IrisResponse(
#             prediction=int(pred),
#             confidence=float(confidence),
#             probabilities=proba_list
#         )
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


from fastapi import APIRouter, HTTPException
from .schemas import IrisRequest, IrisResponse
from .state import app_state

# ✅ Iris species mapping (0=setosa, 1=versicolor, 2=virginica)
IRIS_SPECIES = ["setosa", "versicolor", "virginica"]

inference = APIRouter()

@inference.post("/invocations", response_model=IrisResponse)
async def invocations(iris_request: IrisRequest):
    try:
        if not app_state.model_ready:
            raise HTTPException(status_code=503, detail="Model unavailable")
        
        model = app_state.model_loader.model
        features = iris_request.get_feature_values()
        
        pred = model.predict([features])[0][0]
        proba_list = model.predict_proba([features])[0]
        
        species = IRIS_SPECIES[int(pred)]  # ✅ Map class → species name
        
        return IrisResponse(
            prediction=int(pred),
            species=species,  # ✅ Human-readable species!
            confidence=float(max(proba_list)),
            probabilities=proba_list
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
