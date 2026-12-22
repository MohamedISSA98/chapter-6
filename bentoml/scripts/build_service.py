"""Import the Production model, build the bento and containerize it.

Run from the bentoml folder:
    uv run --no-sync python scripts/build_service.py bento/bentofile.yaml
"""

import subprocess
import sys
from pathlib import Path

from download_model import import_production_model

IMAGE_NAME = "income_classifier_service"


def bentoml_cli(*args: str) -> str:
    # check=True stops the script if a step fails
    result = subprocess.run(
        [sys.executable, "-m", "bentoml", *args],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    return result.stdout


def main():
    bentofile = sys.argv[1] if len(sys.argv) > 1 else "bento/bentofile.yaml"

    model = import_production_model()
    mlflow_version = model.info.metadata["mlflow_version"]
    print(f"Imported MLflow version {mlflow_version} as {model.tag}")

    output = bentoml_cli("build", "-f", bentofile, "--output", "tag")
    bento_tag = output.strip().splitlines()[-1].removeprefix("__tag__:")
    print(f"Built {bento_tag}")

    # Keep the two services' images apart
    suffix = "-drift" if "drift" in Path(bentofile).name else ""
    image = f"{IMAGE_NAME}{suffix}:v{mlflow_version}"
    bentoml_cli("containerize", bento_tag, "-t", image)
    print(f"Created image {image}")


if __name__ == "__main__":
    main()
