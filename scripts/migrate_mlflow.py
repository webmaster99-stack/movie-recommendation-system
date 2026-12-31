"""One-off: copy the MLflow experiment and model registry from one server to another.

Used twice: to back DagsHub up into a local SQLite store before it shuts down, and to load
that store into Databricks, where each version becomes a package with a signature (see
`recsys.registry.register.write_package`). Safe to run again: a run or version that was
already copied (tagged `migrated_from_*`) is not copied twice.

    uv run python scripts/migrate_mlflow.py --source <tracking URI> --target <directory>
    uv run python scripts/migrate_mlflow.py --source sqlite:///<directory>/mlflow.db \
        --target databricks

At the end the two sides are compared, and every copied model bundle is downloaded and
checked against the `bundle_sha256` it was registered with.
"""

import argparse
import io
import sys
import tempfile
from pathlib import Path
from typing import Any

import mlflow
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.entities import Metric, Param, Run, RunTag, ViewType
from mlflow.exceptions import MlflowException

from recsys.registry.register import dir_sha256, write_package
from recsys.utils.config import PROJECT_ROOT
from recsys.utils.mlflow_utils import log_tree, registry_uri_for

NAME = "movie-recsys"
DATABRICKS_NAMES = ("/Shared/movie-recsys", "workspace.default.movie_recsys")
RUN_MARK = "migrated_from_run_id"
VERSION_MARK = "migrated_from_version"
PARENT = "mlflow.parentRunId"


def all_runs(client: MlflowClient, experiment_id: str) -> list[Run]:
    runs: list[Run] = []
    token = None
    while True:
        page = client.search_runs(
            [experiment_id],
            run_view_type=ViewType.ACTIVE_ONLY,
            max_results=500,
            page_token=token,
        )
        runs += page
        token = page.token
        if not token:
            # Oldest first, so a parent run is always copied before its children.
            return sorted(runs, key=lambda run: (run.info.start_time, PARENT in run.data.tags))


def files(client: MlflowClient, run_id: str, path: str | None = None) -> dict[str, int]:
    found: dict[str, int] = {}
    for entry in client.list_artifacts(run_id, path):
        if entry.is_dir:
            found |= files(client, run_id, entry.path)
        else:
            found[entry.path] = entry.file_size or 0
    return found


def copy_run(
    source: MlflowClient, target: MlflowClient, run: Run, experiment_id: str, ids: dict[str, str]
) -> str:
    # Databricks sets `mlflow.user` itself and refuses a client's value.
    tags = {key: value for key, value in run.data.tags.items() if key != "mlflow.user"}
    tags[RUN_MARK] = run.info.run_id
    if PARENT in tags:
        tags[PARENT] = ids[tags[PARENT]]
    new_id = target.create_run(
        experiment_id, start_time=run.info.start_time, run_name=run.info.run_name
    ).info.run_id

    metrics: list[Metric] = []
    for key in run.data.metrics:
        metrics += source.get_metric_history(run.info.run_id, key)
    params = [Param(key, value) for key, value in run.data.params.items()]
    for start in range(0, len(metrics), 1000):
        target.log_batch(new_id, metrics=metrics[start : start + 1000])
    for start in range(0, len(params), 100):
        target.log_batch(new_id, params=params[start : start + 100])

    if files(source, run.info.run_id):
        with tempfile.TemporaryDirectory() as tmp:
            downloaded = mlflow.artifacts.download_artifacts(
                run_id=run.info.run_id,
                artifact_path="",
                dst_path=tmp,
                tracking_uri=source.tracking_uri,
            )
            log_tree(target, new_id, Path(downloaded), "")

    if run.info.status != "RUNNING":
        target.set_terminated(new_id, status=run.info.status, end_time=run.info.end_time)
    # The mark goes on last: a run without it was interrupted and is copied again.
    marked = [RunTag(key, value) for key, value in tags.items()]
    for start in range(0, len(marked), 100):
        target.log_batch(new_id, tags=marked[start : start + 100])
    return new_id


def versions(client: MlflowClient, model: str) -> list[Any]:
    found = client.search_model_versions(f"name='{model}'")
    ordered = sorted(found, key=lambda version: int(version.version))
    return [client.get_model_version(model, version.version) for version in ordered]


def download(client: MlflowClient, uri: str, out: str) -> Path:
    return Path(
        mlflow.artifacts.download_artifacts(
            artifact_uri=uri,
            dst_path=out,
            tracking_uri=client.tracking_uri,
        )
    )


def package_bundle(target: MlflowClient, run_id: str) -> str:
    """Add `package/` (signature + bundle) to a copied run, and return its path."""
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
        bundle = download(target, f"runs:/{run_id}/bundle", tmp)
        write_package(bundle, Path(out))
        log_tree(target, run_id, Path(out), "package")
    return "package"


def copy_registry(
    source: MlflowClient, target: MlflowClient, model: str, ids: dict[str, str]
) -> None:
    try:
        target.create_registered_model(model)
    except MlflowException:
        target.get_registered_model(model)  # it already exists; anything else is raised here
    done = {v.tags.get(VERSION_MARK): v.version for v in versions(target, model)}

    for old in versions(source, NAME):
        if old.version in done:
            continue
        run = target.get_run(ids[old.run_id])
        path = old.source.rsplit("/artifacts/", 1)[1]  # the backup's root is named so too
        if target.tracking_uri == "databricks" and path == "bundle":
            path = package_bundle(target, run.info.run_id)
        new = target.create_model_version(
            name=model,
            source=f"{run.info.artifact_uri}/{path}",
            run_id=run.info.run_id,
            tags=dict(old.tags) | {VERSION_MARK: old.version},
        )
        if str(new.version) != str(old.version):
            raise RuntimeError(f"version {old.version} was copied as version {new.version}")

    for alias, version in source.get_registered_model(NAME).aliases.items():
        target.set_registered_model_alias(model, alias, version)


def check(source: MlflowClient, target: MlflowClient, model: str, ids: dict[str, str]) -> None:
    for old_id, new_id in ids.items():
        old, new = source.get_run(old_id), target.get_run(new_id)
        assert old.data.params == new.data.params, old_id
        assert old.data.metrics.keys() == new.data.metrics.keys(), old_id
        missing = files(source, old_id).keys() - files(target, new_id).keys()
        assert not missing, (old_id, missing)

    old_aliases = {k: str(v) for k, v in source.get_registered_model(NAME).aliases.items()}
    new_aliases = {k: str(v) for k, v in target.get_registered_model(model).aliases.items()}
    assert new_aliases == old_aliases, "aliases differ"
    for version in versions(target, model):
        with tempfile.TemporaryDirectory() as tmp:
            downloaded = download(target, f"models:/{model}/{version.version}", tmp)
            if (downloaded / "bundle").is_dir():
                downloaded = downloaded / "bundle"
            assert dir_sha256(downloaded) == version.tags["bundle_sha256"], version.version
    print(f"checked {len(ids)} runs, aliases {old_aliases} and every bundle's SHA256")


def client_for(uri: str) -> MlflowClient:
    return MlflowClient(tracking_uri=uri, registry_uri=registry_uri_for(uri))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="tracking URI to copy from")
    parser.add_argument("--target", required=True, help="`databricks`, or a backup directory")
    args = parser.parse_args()
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    load_dotenv(PROJECT_ROOT / ".env")

    if args.target == "databricks":
        target_uri, (experiment_name, model), location = "databricks", DATABRICKS_NAMES, None
    else:
        backup = Path(args.target).resolve()
        backup.mkdir(parents=True, exist_ok=True)
        target_uri = f"sqlite:///{(backup / 'mlflow.db').as_posix()}"
        experiment_name, model = NAME, NAME
        location = (backup / "artifacts").as_uri()
    mlflow.set_tracking_uri(target_uri)
    mlflow.set_registry_uri(registry_uri_for(target_uri))
    source, target = client_for(args.source), client_for(target_uri)

    old_experiment = source.get_experiment_by_name(NAME)
    if old_experiment is None:
        raise SystemExit(f"the source has no experiment named {NAME}")
    experiment = target.get_experiment_by_name(experiment_name)
    experiment_id = (
        experiment.experiment_id
        if experiment
        else target.create_experiment(experiment_name, artifact_location=location)
    )

    runs = all_runs(source, old_experiment.experiment_id)
    ids = {
        run.data.tags[RUN_MARK]: run.info.run_id
        for run in all_runs(target, experiment_id)
        if RUN_MARK in run.data.tags
    }
    for number, run in enumerate(runs, start=1):
        if run.info.run_id not in ids:
            ids[run.info.run_id] = copy_run(source, target, run, experiment_id, ids)
        if number % 20 == 0 or number == len(runs):
            print(f"runs: {number}/{len(runs)}", flush=True)

    copy_registry(source, target, model, ids)
    check(source, target, model, ids)


if __name__ == "__main__":
    main()
