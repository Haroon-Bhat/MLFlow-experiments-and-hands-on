from .file_utils import get_root_dir
from .mlflow_utils import get_or_create_experiment
# from utils.file_utils import get_root_dir
# from utils.mlflow_utils import get_or_create_experiment
import mlflow

from typing import Optional
from typing import Dict


import sys
from pathlib import Path

from mlflow_for_ml_dev.src.utils.folder_operations import get_project_root


def mlflow_experiment(name: str, tags: Optional[Dict[str, str]] = None):
    """
    Decorator to set the MLflow experiment name and tags.
    This decorator creates a new experiment if it doesn't exist.
    The decorator modifies the function to accept an `experiment` argument,
    which is the MLflow experiment object.

    :param name: The name of the MLflow experiment.
    :param tags: A dictionary of tags to associate with the experiment.
    :return: A decorator function that sets the MLflow experiment.
    """
    ####
    def get_project_root() -> Path:
        return Path(__file__).parents[3]

###

    def decorator(func, name=name, tags=tags):
        """
        Decorator function to set the MLflow experiment name and tags.
        It creates a new experiment if it doesn't exist.
        The decorator modifies the function to accept an `experiment` argument,
        which is the MLflow experiment object.

        :param func: The function to be decorated.
        :param name: The name of the MLflow experiment.
        :param tags: A dictionary of tags to associate with the experiment.
        :return: The decorated function with the MLflow experiment set.
        """

        def wrapper(*args, **kwargs):
            print(f"Setting MLflow experiment: {name}")
            experiment = get_or_create_experiment(name=name, tags=tags)
            kwargs["mlflow_experiment"] = experiment
            return func(*args, **kwargs)

        return wrapper

    return decorator


def mlflow_client(func):
    """
    Decorator to pass the MLflow client as argument to the function.
    """

    def wrapper(*args, **kwargs):
        print("Setting MLflow client...")
        mlflow_client = mlflow.MlflowClient()
        kwargs["mlflow_client"] = mlflow_client
        return func(*args, **kwargs)

    return wrapper


def mlflow_tracking_uri(func):
    """
    Set the MLflow tracking URI to the local file system.
    """
    print(func.__name__)

    def wrapper(*args, **kwargs):
        print("Setting MLflow tracking URI...")
                ####added by me ############
        #Auto-detect project root (adjust level as needed)
        project_root = Path.cwd()
        while 'mlflow_for_ml_dev' not in [f.name for f in project_root.iterdir()]:
            project_root = project_root.parent
            if project_root == project_root.parent:
                print("❌ Project root not found!")
                break
        sys.path.insert(0, str(project_root))
        print(f"✅ Using project root: {project_root}")
        sys.path.insert(0, str(project_root / 'mlflow_for_ml_dev'))
        mlflow.set_tracking_uri((get_project_root() / 'mlruns').as_uri())



    ###########################

        #mlflow.set_tracking_uri(uri=(get_root_dir() / "mlruns").as_uri())
        return func(*args, **kwargs)

    return wrapper
