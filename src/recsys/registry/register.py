"""Stage `register`: put the exported bundle in the MLflow model registry as the challenger.

The bundle is uploaded as the artifacts of an MLflow run and registered as a new version of
`mlflow.registered_model`, with the `challenger` alias pointing at it. Unity Catalog only
takes models with a signature, so what is uploaded is a package: an `MLmodel` file holding
the signature, next to the untouched `bundle/`. The version is tagged
with the git commit and a SHA256 of the bundle, so a deployed API can say exactly which model
it is serving.

A new challenger does not replace the model in production. Moving the `champion` alias is a
manual step, taken after reading the model card: `python -m recsys.registry.promote`.
"""

import contextlib
import hashlib
import shutil
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import Model, ModelSignature
from mlflow.types.schema import ColSpec, Schema

from recsys.evaluation.evaluate import flatten
from recsys.registry.export import read_json
from recsys.utils.mlflow_utils import log_tree, registered_model_name, tracked_run
from recsys.utils.paths import BUNDLE_DIR

CHALLENGER = "challenger"
CHAMPION = "champion"


def dir_sha256(path: Path) -> str:
    """One hash for a directory: every file's relative path and bytes, in sorted order."""
    digest = hashlib.sha256()
    for file in sorted(f for f in path.rglob("*") if f.is_file()):
        digest.update(file.relative_to(path).as_posix().encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def write_package(bundle: Path, package: Path) -> None:
    """What the registry stores: `bundle/` as it is, plus an `MLmodel` with a signature.

    The signature says what the recommender does: liked movies in, recommended movies out,
    both as MovieLens ids. There is no loader; the API reads the bundle itself.
    """
    shutil.copytree(bundle, package / "bundle")
    movie_ids = Schema([ColSpec("long", "movie_id")])
    Model(signature=ModelSignature(inputs=movie_ids, outputs=movie_ids)).save(package / "MLmodel")


def main() -> None:
    metadata = read_json(BUNDLE_DIR / "metadata.json")
    name = metadata["model"]

    with tracked_run(f"register-{name}", tags={"model": name, "stage": "register"}) as run:
        mlflow.log_params({**metadata["base_params"], **metadata["params"]})
        for split, metrics in metadata["metrics"].items():
            mlflow.log_metrics(flatten(metrics, split))
        client = MlflowClient()
        with tempfile.TemporaryDirectory() as tmp:
            write_package(BUNDLE_DIR, Path(tmp))
            log_tree(client, run.info.run_id, Path(tmp), "package")

        registered_model = registered_model_name()

        with contextlib.suppress(MlflowException):  # it already exists
            client.create_registered_model(registered_model)
        version = client.create_model_version(
            name=registered_model,
            source=f"{run.info.artifact_uri}/package",
            run_id=run.info.run_id,
            tags={
                "model": name,
                "git_commit": run.data.tags["git_commit"],
                "git_dirty": run.data.tags["git_dirty"],
                "bundle_sha256": dir_sha256(BUNDLE_DIR),
            },
        )
        client.set_registered_model_alias(registered_model, CHALLENGER, version.version)
    print(f"registered {name} as {registered_model} v{version.version} ({CHALLENGER})")


if __name__ == "__main__":
    main()
