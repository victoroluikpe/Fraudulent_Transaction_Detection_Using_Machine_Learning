from src.processor.data_processor import data_processor, DataProcessing
from src.modelling.model_training import ModelTraining
from src.logger import configure_logger
from src.modelling.model_tracking import ModelPusher
import sys
import os
from src.exception import MyException

logging = configure_logger()

class TrainingPipeline:
    def TrainModel(self):
        try:
            categorical_features, numerical_features, X_train, X_test, y_train, y_test = data_processor()
            DataProcessor = DataProcessing()

            preprocessor = DataProcessor.Data_processor_Engine(numerical_features=numerical_features, categorical_features=categorical_features)
            TrainingEngine = ModelTraining()
            Trained_Model = TrainingEngine.XGBModelTraining(X_train=X_train, y_train=y_train, preprocessor=preprocessor)
            logging.info(f"model has been successfully trained")
            model_accuracy, model_precision_score, model_recall_score, model_f1_score = TrainingEngine.ModelEvaluation(Trained_Model, X_test=X_test, y_test=y_test)

            logging.info(f"model accuracy = {model_accuracy}, model precision = {model_precision_score}, model recall = {model_recall_score}, model f1 score = {model_f1_score}")

            model_tracking_engine = ModelPusher()
            model_tracking_engine.Model_tracker(model_accuracy, model_f1_score, model_recall_score, model_precision_score, Trained_Model)

            return model_accuracy, model_f1_score, model_recall_score, model_precision_score, Trained_Model

        except Exception as e:
            logging.error(f"error occured while training the model...{e}")
            raise MyException(e, sys)


