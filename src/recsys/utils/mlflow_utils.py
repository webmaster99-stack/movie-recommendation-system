"""MLflow setup shared by every training/evaluation stage.

Tracking goes to MLFLOW_TRACKING_URI when it is set (`databricks`, with DATABRICKS_HOST and
DATABRICKS_TOKEN), otherwise to a local SQLite file, so a stranger can run everything with no
accounts. On Databricks the registry is Unity Catalog, and names differ: see the helpers below.
Every run is tagged with the exact code and config it came from.
"""

import io
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any

import mlflow
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.entities import Run

from recsys.utils.config import PARAMS_PATH, PROJECT_ROOT, load_params


def _git(*args: str) -> str:
    try:
        out = subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return out.stdout.strip()


DATABRICKS = "databricks"


def registry_uri_for(tracking_uri: str) -> str:
    """The registry that goes with a tracking server."""
    return "databricks-uc" if tracking_uri == DATABRICKS else tracking_uri


def registered_model_name() -> str:
    """The model's name in the registry `configure_mlflow` selected.

    Unity Catalog names have three levels, `<catalog>.<schema>.<model>`; the model part is
    `mlflow.registered_model` with underscores. Elsewhere the name is used as it is.
    """
    name: str = load_params()["mlflow"]["registered_model"]
    if mlflow.get_tracking_uri() != DATABRICKS:
        return name
    schema = os.environ.get("MLFLOW_UC_SCHEMA") or "workspace.default"
    return f"{schema}.{name.replace('-', '_')}"


def configure_mlflow() -> str:
    # With a remote server MLflow prints a "View run" link starting with an emoji when a run
    # ends. A Windows console (cp1252) can't encode it and the stage would crash.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    # Variables already set in the environment (e.g. CI secrets) win over the .env file.
    load_dotenv(PROJECT_ROOT / ".env")
    params = load_params()["mlflow"]
    name = params["experiment_name"]
    remote_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if remote_uri:
        mlflow.set_tracking_uri(remote_uri)
        mlflow.set_registry_uri(registry_uri_for(remote_uri))
        # Databricks experiments are workspace paths.
        mlflow.set_experiment(f"/Shared/{name}" if remote_uri == DATABRICKS else name)
        return remote_uri

    local_uri = f"sqlite:///{(PROJECT_ROOT / params['local_db']).as_posix()}"
    mlflow.set_tracking_uri(local_uri)
    mlflow.set_registry_uri(local_uri)
    if mlflow.get_experiment_by_name(name) is None:
        # Pin artifacts to the project root instead of wherever the process was started from.
        artifacts = (PROJECT_ROOT / params["local_artifacts"]).as_uri()
        mlflow.create_experiment(name, artifact_location=artifacts)
    mlflow.set_experiment(name)
    return local_uri


def log_tree(client: MlflowClient, run_id: str, directory: Path, artifact_path: str) -> None:
    """Upload a directory's files under `artifact_path`, keeping its subdirectories.

    Instead of `log_artifacts`, which on Windows sends Databricks subdirectory names with
    backslashes: the files are stored, but no download of the folder finds them again.
    """
    for file in sorted(f for f in directory.rglob("*") if f.is_file()):
        folder = PurePosixPath(artifact_path) / file.relative_to(directory).parent.as_posix()
        parent = folder.as_posix()
        client.log_artifact(run_id, str(file), None if parent == "." else parent)


@contextmanager
def tracked_run(run_name: str, tags: dict[str, Any] | None = None) -> Iterator[Run]:
    """Start an MLflow run tagged with git commit and config files for traceability."""
    configure_mlflow()
    provenance = {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": str(bool(_git("status", "--porcelain"))),
    }
    with mlflow.start_run(run_name=run_name, tags={**provenance, **(tags or {})}) as run:
        for path in (PARAMS_PATH, PROJECT_ROOT / "uv.lock", PROJECT_ROOT / "dvc.lock"):
            if path.exists():
                mlflow.log_artifact(str(path), artifact_path="provenance")
        yield run
