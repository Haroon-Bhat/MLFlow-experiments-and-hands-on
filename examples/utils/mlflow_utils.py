import mlflow
from typing import Dict
from typing import Optional
from pathlib import Path


import sys
from pathlib import Path

import mlflow
from mlflow_for_ml_dev.src.utils.folder_operations import get_project_root


def get_or_create_experiment(
    name: str, tags: Optional[Dict[str, str]] = None
) -> mlflow.entities.Experiment:
    """
    Get or create an experiment in MLflow.

    :param name: Name of the experiment.
    :param tags: Tags to set for the experiment.
    :return experiment: The experiment object.
    """


    experiment = mlflow.get_experiment_by_name(name=name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(name, tags=tags)
        print(f"Experiment created with ID: {experiment_id}")

    experiment = mlflow.set_experiment(experiment_name=name)

    return experiment


def set_mlflow_tracking_uri(path: str) -> None:
    """
    Set the MLflow tracking URI.

    :param path: Path to the MLflow tracking server.
    """

        ####added by me ############
    # Auto-detect project root (adjust level as needed)
    # project_root = Path.cwd()
    # while 'mlflow_for_ml_dev' not in [f.name for f in project_root.iterdir()]:
    #     project_root = project_root.parent
    #     if project_root == project_root.parent:
    #         print("❌ Project root not found!")
    #         break
    # sys.path.insert(0, str(project_root))
    # print(f"✅ Using project root: {project_root}")
    # sys.path.insert(0, str(project_root / 'mlflow_for_ml_dev'))



    ###########################

    mlflow.set_tracking_uri(path)
    #mlflow.set_tracking_uri(uri=(get_project_root() / 'mlruns').as_uri())


def set_alias_to_latest_version(
    registered_model_name: str, alias: str, client: mlflow.MlflowClient
) -> None:
    """
    Set the alias to the latest version of the model.

    :param registered_model_name: Name of the model.
    :param alias: Alias to set for the model version.
    :param client: MLflow client.
    """
    # Set the model version alias to "production"
    model_version = mlflow.search_model_versions(
        filter_string=f"name='{registered_model_name}'",
        max_results=1,
    )[0]
    print(f"Model version: {model_version.version}")
    print(f"Model name: {model_version.name}")
    client.set_registered_model_alias(
        name=registered_model_name,
        version=model_version.version,
        alias=alias,
    )
    print(f"Alias '{alias}' set to model version {model_version.version}.")
