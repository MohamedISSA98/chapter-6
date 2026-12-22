import os
import pickle

import bentoml
import mlflow
from mlflow.tracking import MlflowClient

os.environ.setdefault("AWS_ACCESS_KEY_ID", "minio")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "minio123")
os.environ.setdefault("AWS_ENDPOINT_URL", "http://localhost:9000")
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))

MODEL_NAME = "random-forest-classifier"
MODEL_STAGE = "Production"


def import_production_model() -> bentoml.Model:
    versions = MlflowClient().get_latest_versions(MODEL_NAME, stages=[MODEL_STAGE])
    if not versions:
        raise SystemExit(f"No version of {MODEL_NAME} is in the {MODEL_STAGE} stage")
    version = versions[0]

    # Same run as the model, so the columns always match it
    column_list_path = mlflow.artifacts.download_artifacts(
        f"runs:/{version.run_id}/column_list.pkl"
    )
    with open(column_list_path, "rb") as f:
        column_list = pickle.load(f)

    return bentoml.mlflow.import_model(
        MODEL_NAME,
        # The exact version, not the stage, in case the stage changes meanwhile
        model_uri=f"models:/{MODEL_NAME}/{version.version}",
        custom_objects={"column_list": column_list},
        metadata={
            "mlflow_version": str(version.version),
            "mlflow_run_id": version.run_id,
        },
    )


if __name__ == "__main__":
    model = import_production_model()
    print(f"Imported MLflow version {model.info.metadata['mlflow_version']} as {model.tag}")
