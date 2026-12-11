import mlflow.sklearn
import mlflow
from config.constant import model_name, model_version

from src.utility.setup_mlflow import setup_mlflow
from mlflow.tracking import MlflowClient


setup_mlflow()
def load_registered_model():
    """
    load registered model from mlflow
    """

    Model_name = model_name
    Model_version = model_version

    model_uri = f"models:/{Model_name}/{Model_version}"

    model = mlflow.sklearn.load_model(model_uri)

    return model

def get_existing_model_metrics(experiment_name):
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if not experiment:
        return None

    runs = client.search_runs([experiment.experiment_id])
    if not runs:
        return None
    existing_model_metrics = sorted(
        runs,
        key=lambda x:x.data.metrics.get('f1_score', 0),
        reverse=True
    )[0]

    return existing_model_metrics
    
def get_existing_model_f1_score(experiment_name):
    best_runs = get_existing_model_metrics(experiment_name=experiment_name)
    if best_runs is None:
        return None


    return best_runs.data.metrics.get("f1_score", 0)
