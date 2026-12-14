
import mlflow
from mlflow.tracking import MlflowClient

#from src.utility.mlflow_setup import setup_mlflow

# Initialize your existing DagsHub / MLflow configuration
#setup_mlflow()
mlflow.set_tracking_uri("https://dagshub.com/victoroluikpe/Fraudulent_Transaction_Detection_For_Finlora_Company.mlflow")

client = MlflowClient()

print("\n========== REGISTERED MODELS ==========\n")

try:
    registered_models = client.search_registered_models()

    if not registered_models:
        print("NO REGISTERED MODELS FOUND")

    for registered_model in registered_models:

        print("MODEL NAME:", registered_model.name)

        for version in registered_model.latest_versions:
            print("VERSION:", version.version)
            print("STATUS:", version.status)
            print("RUN ID:", version.run_id)
            print("SOURCE:", version.source)

        print("-----------------------------------")

except Exception as e:
    print("MLflow Registry Error:", repr(e))

print("\n========== EXPERIMENTS ==========\n")

for experiment in client.search_experiments():
    print(
        "EXPERIMENT:",
        experiment.name,
        "| ID:",
        experiment.experiment_id
    )
