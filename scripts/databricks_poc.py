"""Throwaway proof of concept: can the registry we need live on Databricks Free Edition?

Logs a run, registers a dummy package (a hand-written `MLmodel` with a signature, plus a
`bundle/` folder), sets an alias and a tag, downloads it by `models:/name/version`, compares
the bytes and deletes what it created. Exits non-zero at the first step that fails.

    uv run python scripts/databricks_poc.py            # Databricks, from DATABRICKS_HOST/TOKEN
    uv run python scripts/databricks_poc.py --local    # a temporary SQLite store
"""

import argparse
import io
import sys
import tempfile
from pathlib import Path

import mlflow
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.models import Model, ModelSignature
from mlflow.types.schema import ColSpec, Schema

EXPERIMENT = "/Shared/movie-recsys-poc"
MODEL = "workspace.default.movie_recsys_poc"
PAYLOAD = bytes(range(256)) * 4096  # 1 MiB, enough to go through the real artifact store


def step(message: str) -> None:
    print(f"ok: {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    # MLflow prints an emoji after a run, which a Windows console (cp1252) cannot encode.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        if args.local:
            tracking = registry = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
        else:
            tracking, registry = "databricks", "databricks-uc"
        mlflow.set_tracking_uri(tracking)
        mlflow.set_registry_uri(registry)
        client = MlflowClient()

        if args.local:
            client.create_experiment(EXPERIMENT, artifact_location=(root / "store").as_uri())
        mlflow.set_experiment(EXPERIMENT)
        step("experiment")

        package = root / "package"
        (package / "bundle").mkdir(parents=True)
        (package / "bundle" / "weights.bin").write_bytes(PAYLOAD)
        ids = Schema([ColSpec("long", "movie_id")])
        Model(signature=ModelSignature(inputs=ids, outputs=ids)).save(package / "MLmodel")

        with mlflow.start_run(run_name="poc") as run:
            mlflow.log_param("answer", 42)
            mlflow.log_metric("score", 0.5)
            mlflow.log_artifacts(str(package), artifact_path="package")
        step("run with params, metrics and artifacts")

        client.create_registered_model(MODEL)
        try:
            version = client.create_model_version(
                name=MODEL,
                source=f"{run.info.artifact_uri}/package",
                run_id=run.info.run_id,
                tags={"bundle_sha256": "abc", "git_commit": "abc"},
            )
            step(f"registered version {version.version}")
            client.set_registered_model_alias(MODEL, "champion", version.version)
            client.set_model_version_tag(MODEL, version.version, "gate_passed", "true")
            found = client.get_model_version_by_alias(MODEL, "champion")
            assert found.version == version.version and found.tags["gate_passed"] == "true"
            step("alias and tags")

            downloaded = Path(
                mlflow.artifacts.download_artifacts(
                    artifact_uri=f"models:/{MODEL}/{version.version}",
                    dst_path=str(root / "download"),
                    tracking_uri=tracking,
                    registry_uri=registry,
                )
            )
            assert (downloaded / "bundle" / "weights.bin").read_bytes() == PAYLOAD
            step("downloaded by models:/name/version, bytes match")
        finally:
            for found_version in client.search_model_versions(f"name='{MODEL}'"):
                client.delete_model_version(MODEL, found_version.version)
            client.delete_registered_model(MODEL)
            client.delete_run(run.info.run_id)
            step("cleaned up")


if __name__ == "__main__":
    main()
