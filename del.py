import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = mlflow.tracking.MlflowClient()

client.delete_run("2919ecbcec6a40e6849342e32e8104bd")