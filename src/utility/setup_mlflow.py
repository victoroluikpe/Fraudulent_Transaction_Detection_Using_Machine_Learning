import dagshub
import mlflow
import mlflow.sklearn
from dotenv import load_dotenv
from config.constant import experiment_name, repo_owner, repo_name

load_dotenv(override=True)
import os

# Local environmemt access to mlflow
def setup_mlflow():
    '''
    Intializing mlflow tracking for our project
    '''
    dagshub.init(repo_owner=repo_owner, repo_name=repo_name, mlflow=True)
    mlflow.set_experiment(experiment_name)