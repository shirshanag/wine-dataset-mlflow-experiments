import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,confusion_matrix
import seaborn as sns 
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

mlflow.set_tracking_uri("http://127.0.0.1:5000")

# load the data
wine=load_wine()
X=wine.data
y=wine.target

# split the data
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

# Defining params
max_depth=10
n_estimator=10

# Mention the experiments
mlflow.set_experiment('Shirsha-Exp')
with mlflow.start_run():
    rf=RandomForestClassifier(max_depth=max_depth,n_estimators=n_estimator)
    rf.fit(X_train,y_train)
    y_predict=rf.predict(X_test)
    acc_score=accuracy_score(y_test,y_predict)
    print(acc_score)
    cm=confusion_matrix(y_test,y_predict)
    plt.figure(figsize=(6,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=wine.target_names, yticklabels=wine.target_names)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')

    mlflow.log_metric('accuracy',acc_score) # logging the metric-accuracy
    mlflow.log_param('max_depth',max_depth) # logging the params
    mlflow.log_param('n_estimator',n_estimator) # logging the params
    mlflow.log_artifact('confusion_matrix.png') # logging the confusion matrix 
    mlflow.log_artifact(__file__)
    # Setting tags
    mlflow.set_tags({'Author':'Shirsha','project':'wine-dataset-mlflow-exp'})

# Logging the model
    mlflow.sklearn.log_model(rf,artifact_path="Random Forest model",skops_trusted_types=["sklearn.tree._tree.Tree"]
)


