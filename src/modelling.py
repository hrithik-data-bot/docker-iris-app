"""module for ML models"""

import mlflow
from mlflow.models import infer_signature, validate_serving_input
from mlflow.models import convert_input_example_to_serving_input

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

import data_loader

DATA = data_loader.data_loader()

# MLFlow Tracking URI and Experiment
mlflow.set_tracking_uri("http://localhost:5000/")
mlflow.set_experiment("Iris Experiment")

