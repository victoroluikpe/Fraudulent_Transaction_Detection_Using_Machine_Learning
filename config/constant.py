import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'dataset', 'FinLora_Customer_Transaction_Dataset.csv')

model_name = "Fraud_Detection_XGBoost_Pipeline"
model_version = "latest"
experiment_name = "Fraudulent_Transaction_Detection_model_for_Finlora"
repo_owner='victoroluikpe'
repo_name='Fraudulent_Transaction_Detection_For_Finlora_Company'
csv_path = os.path.join(BASE_DIR, 'dataset', 'artifacts', 'Cleaned_Data.csv') 


