import bentoml
from src.constants import *
from src.income_classifier_users import IncomeClassifierUsers
from bentoml.io import JSON
from typing import Any, Dict
from src.data_mapper import InputMapper, OutputMapper

from dotenv import dotenv_values
import os

income_clf_model = bentoml.mlflow.get("random-forest-classifier:latest")
income_clf_runner = income_clf_model.to_runner()  # A
full_input_spec = JSON(pydantic_model=IncomeClassifierUsers)
svc = bentoml.Service(
    "income_classifier_service",
    runners=[income_clf_runner],
)


@svc.on_startup
async def initialise(context: bentoml.Context):
    from src.feature_store import DataStore, get_redis_password

    config = dotenv_values(ENV_FILE_NAME)  # C
    os.environ["FEAST_S3_ENDPOINT_URL"] = config["FEAST_S3_ENDPOINT_URL"]
    os.environ["AWS_ENDPOINT_URL"] = config["FEAST_S3_ENDPOINT_URL"]

    # Imported together with the model by scripts/download_model.py
    col_list = income_clf_model.custom_objects["column_list"]  # E
    feature_store = DataStore(
        config["MINIO_HOST"],
        config["MINIO_ACCESS_KEY"],
        config["MINIO_SECRET_KEY"],
        config["FEATURE_REGISTRY_BUCKET_NAME"],
        config["FEATURE_REGSITRY_FILE_NAME"],
        config["FEAST_S3_ENDPOINT_URL"],
        config["FEAST_REDIS_HOST"],
        get_redis_password(),
    )  # F
    context.state["store"] = feature_store.init_feature_store()  # G
    context.state["col_list"] = col_list
    context.state["feature_list"] = [
        "demographic:Sex",
        "demographic:Native_country",
        "demographic:Race",
        "relationship:Relationship",
        "relationship:Marital-Status",  # Make sure there's no extra colon in the actual feature name
        "occupation:Workclass",
        "occupation:Education",
        "occupation:Occupation",
    ]


@svc.api(input=full_input_spec, output=JSON(), route="/predict")
def predict(inputs: IncomeClassifierUsers, ctx: bentoml.Context) -> Dict[str, Any]:
    input_dict = inputs.dict()  # A
    feature_df = (
        ctx.state["store"]
        .get_online_features(
            features=ctx.state["feature_list"], entity_rows=[input_dict]
        )
        .to_df()
    )  # B
    feature_df.drop(columns=["user_id"], inplace=True)
    data_mapper = InputMapper(feature_df, ctx.state["col_list"])
    input_df = data_mapper.generate_pandas_dataframe()  # C
    output_mapper = OutputMapper(income_clf_runner.predict.run(input_df)[0])  # D
    return {
        "income_category": output_mapper.map_prediction(),
        "user_id": input_dict["user_id"],
    }  # E
