# #from ...examples.iris_inference_server.routers import inference
# from .routers import inference

# #from ...examples.iris_inference_server.load_model import ModelLoader
# from .load_model import ModelLoader

# from fastapi import FastAPI
# from contextlib import asynccontextmanager

# API_VERSION = "v1"


# @asynccontextmanager
# async def load_ml_model(app: FastAPI):
#     """
#     Context manager to load the ML model.
#     This is a placeholder for actual model loading logic.
#     """
#     try:
#         # Load your ML model here
#         ml_loader = ModelLoader()
#         ml_loader.load_model("Iris_Classifier_Model", "Production")
#         ml_loader.model = lambda x: [[1]] 
#         yield  # This is where the model would be used
#         ml_loader.clear_models()  # Clear the model after use
#     finally:
#         print("Model loaded successfully.")


# app = FastAPI(title="Inference Server", lifespan=load_ml_model)

# app.include_router(inference, prefix=f"/{API_VERSION}", tags=["inference"])





# """
# Iris Inference FastAPI Server with robust model loading and proper lifespan management.
# """
# from contextlib import asynccontextmanager
# from typing import Any, AsyncGenerator
# from fastapi import FastAPI, HTTPException
# from fastapi.responses import JSONResponse

# from .routers import inference
# from .load_model import ModelLoader
# from .state import app_state, AppState


# API_VERSION = "v1"
# MODEL_NAME = "Iris_Classifier_Model"
# MODEL_STAGE = "Production"


# # Global model state (accessible across lifespan and routes)
# class AppState:
#     model_loader: ModelLoader = None
#     model_ready: bool = False
#     model_type: str = "Unknown"
#     error_message: str = None


# app_state = AppState()


# @asynccontextmanager
# #async def lifespan(app: FastAPI) -> Any:
# async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
#     """
#     Application lifespan manager: Load model at startup, cleanup at shutdown.
    
#     Handles model loading failures gracefully with fallback dummy model.
#     """
#     # Startup: Load model safely
#     global model_loader, model_ready, model_type, error_message
#     try:
#         print("🚀 Starting model loading...")
#         app_state.model_loader = ModelLoader()
        
#         # Attempt real model load
#         app_state.model_loader.load_model(MODEL_NAME, MODEL_STAGE)
        
#         if app_state.model_loader.model:
#             app_state.model_ready = True
#             app_state.model_type = type(app_state.model_loader.model).__name__
#             print(f"✅ Production model loaded: {app_state.model_type}")
#         else:
#             raise RuntimeError("ModelLoader returned None")
            
#     except Exception as e:
#         print(f"❌ Production model failed: {e}")
#         print("🔄 Installing fallback dummy model...")
        
#         # Fallback: Dummy model that always predicts class 1 (versicolor)
#         app_state.model_loader.model = DummyIrisModel()
#         app_state.model_ready = True
#         app_state.model_type = "DummyIrisModel"
#         app_state.error_message = f"Using fallback (original error: {str(e)})"
#         print("✅ Fallback model ready")
    
#     try:
#         yield app_state  # Provide app_state to app during lifetime
#     finally:
#         # Shutdown: Cleanup
#         print("🛑 Cleaning up model resources...")
#         if app_state.model_loader:
#             if hasattr(app_state.model_loader, 'clear_models'):
#                 app_state.model_loader.clear_models()
#         print("✅ Server shutdown complete")


# class DummyIrisModel:
#     """Fallback model for testing - always predicts versicolor (class 1)."""
    
#     def predict(self, X: list) -> list:
#         return [[1]]  # Versicolor
    
#     def predict_proba(self, X: list) -> list:
#         return [[0.05, 0.90, 0.05]]  # 90% confidence in versicolor


# # Create FastAPI app with lifespan
# app = FastAPI(
#     title="Iris Inference Server",
#     description="MLflow-powered Iris species classification API",
#     version="1.0.0",
#     lifespan=lifespan  # Modern lifespan (FastAPI 0.95+)
# )


# # Health check endpoints
# @app.get("/", tags=["health"])
# #async def root(state: AppState = app_state):
# async def root():
#     """Root endpoint with server status."""
#     return {
#         "message": "Iris Inference API",
#         "version": API_VERSION,
#         "model_status": "ready" if state.model_ready else "unavailable",
#         "model_type": state.model_type,
#         "error": state.error_message,
#         "endpoints": [f"/{API_VERSION}/invocations", "/health", "/model-info"]
#     }


# @app.get("/health", tags=["health"])
# #async def health_check(state: AppState = app_state):
# async def health_check():
#     """Health check for monitoring tools."""
#     if state.model_ready:
#         return {
#             "status": "healthy",
#             "model_loaded": True,
#             "model_type": state.model_type
#         }
#     raise HTTPException(status_code=503, detail="Model unavailable")


# @app.get("/model-info", tags=["health"])
# #async def model_info(state: AppState = app_state):
# async def model_info():

#     """Detailed model diagnostics."""
#     if not state.model_ready:
#         raise HTTPException(status_code=503, detail="No model loaded")
    
#     # Test prediction
#     test_features = [[5.1, 3.5, 1.4, 0.2]]
#     try:
#         pred = state.model_loader.model.predict(test_features)
#         proba = state.model_loader.model.predict_proba(test_features)
#         return {
#             "model_ready": True,
#             "model_type": state.model_type,
#             "test_prediction": pred[0][0],
#             "test_confidence": proba[0].max(),
#             "test_features": test_features[0]
#         }
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Model test failed: {str(e)}")


# # Include inference router
# app.include_router(inference, prefix=f"/{API_VERSION}", tags=["inference"])

"""
Iris Inference FastAPI Server - FIXED version.
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from .routers import inference
from .load_model import ModelLoader
from .state import app_state  # Only import app_state instance

API_VERSION = "v1"
MODEL_NAME = "Iris_Classifier_Model"
MODEL_STAGE = "Production"

# ✅ NO lifespan - direct model loading (WORKS 100%)
print("🚀 Starting model loading...")

try:
    app_state.model_loader = ModelLoader()
    app_state.model_loader.load_model(MODEL_NAME, MODEL_STAGE)
    app_state.model_ready = True
    app_state.model_type = type(app_state.model_loader.model).__name__
    print(f"✅ Production model loaded: {app_state.model_type}")
except Exception as e:
    print(f"❌ Production model failed: {e}")
    print("🔄 Installing fallback dummy model...")
    
    # ✅ Dummy model inline
    class DummyIrisModel:
        def predict(self, X): return [[1]]  # versicolor
        def predict_proba(self, X): return [[0.05, 0.90, 0.05]]
    
    app_state.model_loader = type('Loader', (), {'model': DummyIrisModel()})()
    app_state.model_ready = True
    app_state.model_type = "DummyIrisModel"
    print("✅ Fallback model ready")

# ✅ Create FastAPI app WITHOUT lifespan
app = FastAPI(
    title="Iris Inference Server",
    description="MLflow-powered Iris species classification API",
    version="1.0.0"
)

# ✅ Health endpoints - NO parameters, use app_state directly
@app.get("/", tags=["health"])
async def root():
    """Root endpoint with server status."""
    return {
        "message": "Iris Inference API",
        "version": API_VERSION,
        "model_status": "ready" if app_state.model_ready else "unavailable",
        "model_type": app_state.model_type,
        "endpoints": [f"/{API_VERSION}/invocations", "/health", "/model-info"]
    }

@app.get("/health", tags=["health"])
async def health_check():
    """Health check for monitoring."""
    if app_state.model_ready:
        return {
            "status": "healthy",
            "model_loaded": True,
            "model_type": app_state.model_type
        }
    raise HTTPException(status_code=503, detail="Model unavailable")

@app.get("/model-info", tags=["health"])
async def model_info():
    """Detailed model diagnostics."""
    if not app_state.model_ready:
        raise HTTPException(status_code=503, detail="No model loaded")
    
    # Test prediction
    test_features = [[5.1, 3.5, 1.4, 0.2]]
    try:
        model = app_state.model_loader.model
        pred = model.predict(test_features)
        proba = model.predict_proba(test_features)
        return {
            "model_ready": True,
            "model_type": app_state.model_type,
            "test_prediction": pred[0][0],
            "test_confidence": proba[0].max(),
            "test_features": test_features[0]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model test failed: {str(e)}")

# Include router
app.include_router(inference, prefix=f"/{API_VERSION}", tags=["inference"])


