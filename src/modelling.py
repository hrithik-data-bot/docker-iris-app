"""module for ML models"""

import os
import json
import pickle
import time
from datetime import datetime

import mlflow
from mlflow.models import infer_signature, validate_serving_input
from mlflow.models import convert_input_example_to_serving_input

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score

import data_loader

DATA = data_loader.data_loader()
SCALER = StandardScaler()

# MLFlow Tracking URI and Experiment
mlflow.set_tracking_uri("http://localhost:5000/")
mlflow.set_experiment("Iris Experiment")

# Train Test Split
X, y = DATA.drop('target', axis=1).values, DATA['target'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    stratify=y, random_state=52)

X_train_scaled, X_test_scaled = SCALER.fit_transform(X_train), SCALER.transform(X_test)

with open(f"models/{type(SCALER).__name__.lower()}.pkl", 'wb') as file:
    pickle.dump(SCALER, file)
    print(f"Scaler saved to models/{type(SCALER).__name__.lower()}.pkl")

# MLFlow Run
with mlflow.start_run():

    model = SVC()
    
    start = time.perf_counter()

    print("Training started at:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    model.fit(X_train_scaled, y_train)
    
    minutes = (time.perf_counter() - start) / 60
    print("Training ended at:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    
    print(f"{type(model).__name__} model trained.")
    y_pred = model.predict(X_test_scaled)
    print(f"Total training time: {minutes:.2f} minutes")

    mlflow.log_params(params=model.get_params())
    mlflow.log_param('model', type(model).__name__)
    mlflow.set_tags({'author':'hrithik', 'model':type(model).__name__, 'data':'iris'})
    mlflow.log_metric('accuracy', accuracy_score(y_test, y_pred))
    mlflow.log_metric('precision', precision_score(y_test, y_pred, average='macro'))
    mlflow.log_metric('recall', recall_score(y_test, y_pred, average='macro'))
    
    metrics = {'accuracy': accuracy_score(y_test, y_pred),
               'precision': precision_score(y_test, y_pred, average='macro'),
               'recall': recall_score(y_test, y_pred, average='macro'),
               'training_minutes': minutes}

    os.makedirs('metrics', exist_ok=True)
    with open(f"metrics/{type(model).__name__.lower()}.json", 'w') as file:
        json.dump(metrics, file, indent=2)
    print(f"Metrics saved to metrics/{type(model).__name__.lower()}.json")


    signature = infer_signature(X_train_scaled, y_train)
    model_info = mlflow.sklearn.log_model(sk_model=model, artifact_path=f'iris_{type(model).__name__}_model',
                                          signature=signature, input_example=X_train_scaled,
                                          registered_model_name=f'{type(model).__name__}_model')
    validate_serving_input(model_info.model_uri, convert_input_example_to_serving_input(X_train_scaled))

    os.makedirs('models', exist_ok=True)
    with open(f"models/{type(model).__name__.lower()}_best_model.pkl", 'wb') as file:
        pickle.dump(model, file)
    print(f"Model saved to models/{type(model).__name__.lower()}_best_model.pkl")