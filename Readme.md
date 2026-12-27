# Design a Machine Learning System (From Scratch) Chapter 6
## Getting Started

This project uses [uv](https://docs.astral.sh/uv/) to manage the virtual environments and dependencies. There are two uv projects, each with its own `pyproject.toml` and `uv.lock`: `bentoml` and `evidently/kubeflow-pipeline`.

Install uv if you don't already have it:
```
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### BentoML
The two services pin different MLflow versions, so each one has its own dependency group. Only one group is installed in `.venv` at a time.

`scripts/build_service.py` creates the Docker image of a service in one command. It
1. imports the `Production` model and its `column_list.pkl` from MLflow into the local BentoML store,
2. builds the bento,
3. containerizes it, using the MLflow model version as the image tag.

It needs Docker, MLflow and Minio, so run the MLflow and Minio port-forward commands below first.

For the service without data drift detection
```
cd bentoml
uv sync
uv run --no-sync python scripts/build_service.py bento/bentofile.yaml
```
This creates `income_classifier_service:v<mlflow_version>`.

For the service with data drift detection
```
cd bentoml
uv sync --no-group service --group drift
uv run --no-sync python scripts/build_service.py bento/bentofile_with_drift.yaml
```
This creates `income_classifier_service-drift:v<mlflow_version>`.

The model and its column list are packaged in the image, so run the script again and redeploy after promoting a new model version in MLflow.

The bento images install `requirements.txt` / `requirements_with_drift.txt`, which are exported from `uv.lock`. Don't edit them by hand: after changing dependencies in `pyproject.toml`, regenerate them by running
```
uv lock
uv export --no-hashes -o requirements.txt
uv export --no-hashes --no-group service --group drift -o requirements_with_drift.txt
```
Before running the BentoML service locally please run the following port-forward commands
```
kubectl port-forward svc/mlflow-service -n mlflow 5000:5000
kubectl port-forward svc/redis-deployment-master -n redis 6379:6379
kubectl port-forward svc/minio-service 9000:9000 -n kubeflow
kubectl port-forward svc/evidently-service-internal 8000:8000 -n evidently # For data drift detection service
```
Also please validate the environment config in .env and production.env files. They should have the correct values for the environment/configuration variables. Especially Redis/Minio/MLFlow/Feast/Evidently.

The Redis password is not in these files. The service reads it from the `FEAST_REDIS_PASSWORD` environment variable and does not start without it. Take it from the secret created by the Redis chart (PowerShell)
```
$env:FEAST_REDIS_PASSWORD = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String((kubectl get secret redis-deployment -n redis -o jsonpath="{.data.redis-password}")))
```
or in bash
```
export FEAST_REDIS_PASSWORD=$(kubectl get secret redis-deployment -n redis -o jsonpath="{.data.redis-password}" | base64 -d)
```

Can make the service available on local by running docker run command. `-e FEAST_REDIS_PASSWORD` without a value passes the variable set above

```
docker run --rm -p 3000:3000 -e BENTOML_API_WORKERS=1 -e FEAST_REDIS_PASSWORD income_classifier_service:v<mlflow_version>
```
BentoML starts one API worker per CPU core by default. `BENTOML_API_WORKERS=1` keeps memory use low, which is enough for local testing.

**Before building Bento for Production please change the ENV variable in bentofile.yaml to production**

### Yatai
Yatai needs Postgres and S3 storage. `bentoml/yatai/dependencies.yaml` runs both in the `yatai-system` namespace. Run these commands in bash.

Create the namespace and the credentials (once only, because the database keeps the first password)
```
kubectl create ns yatai-system
PG=$(openssl rand -hex 16); SK=$(openssl rand -hex 20)
kubectl create secret generic yatai-deps -n yatai-system \
  --from-literal=pg_password="$PG" \
  --from-literal=s3_access_key=yatai \
  --from-literal=s3_secret_key="$SK" \
  --from-literal=s3.json='{"identities":[{"name":"yatai","credentials":[{"accessKey":"yatai","secretKey":"'"$SK"'"}],"actions":["Admin","Read","Write","List","Tagging"]}]}'
```
Install the dependencies and Yatai
```
kubectl apply -f bentoml/yatai/dependencies.yaml
helm repo add bentoml https://bentoml.github.io/helm-charts
helm repo update bentoml
helm install yatai-test bentoml/yatai --version 1.1.13 -n yatai-system -f bentoml/yatai/values.yaml
```
Print the link for creating the admin account
```
TOKEN=$(kubectl get secret yatai-test-env -n yatai-system -o jsonpath="{.data.YATAI_INITIALIZATION_TOKEN}" | base64 --decode)
echo "http://localhost/setup?token=$TOKEN"
```
Create an API token in the Yatai UI, then log in and push a bento from the `bentoml` directory
```
uv run --no-sync bentoml yatai login --endpoint http://localhost --api-token <token>
uv run --no-sync bentoml push income_classifier_service:<tag_id>
```

### Evidently

Build and run the Evidently UI. The volume keeps the projects and reports.
```
docker build -t <docker-username>/evidently-ui:0.5.0 evidently/ui
docker run -d --name evidently-ui -p 8000:8000 -v evidently-workspace:/app/workspace <docker-username>/evidently-ui:0.5.0
```
When it runs this way it is already on localhost:8000, so skip the port-forward below, which is for Evidently running in Kubernetes.
The Evidently scripts and the Kubeflow pipeline share the environment in `evidently/kubeflow-pipeline`, which `uv run` creates on first use.

port forward to evidently service before running the command
```
kubectl port-forward svc/evidently-service-internal 8000:8000 -n evidently
```
Creat a remote project by running the following command
```
cd evidently
uv run --project kubeflow-pipeline python scripts/create_remote_project.py
```
Can build a dashboard in the remote workspace for the incom-classifier project by running the following command
```
cd evidently
uv run --project kubeflow-pipeline python scripts/build_evidently_dashboard.py
```
Once done can setup compile the Kubeflow pipeline by running the following command
```
cd evidently/kubeflow-pipeline
uv run python inference_pipeline.py
```
Can run the pipeline by uploading the pipeline yaml file to Kubeflow pipeline UI. Can you the makefile to build and push docker images. THe command to build and push the docker image for data-drift is
```
make build-detect-drift
make push-detect-drift
```
The component images install the dependencies pinned in `pyproject.toml` / `uv.lock` with uv, so run `uv lock` after changing dependencies and before building.