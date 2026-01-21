"""Global application state."""
from typing import Optional
from .load_model import ModelLoader

class AppState:
    model_loader: Optional[ModelLoader] = None
    model_ready: bool = False
    model_type: str = "Unknown"
    error_message: str = None

# Global instance
app_state = AppState()