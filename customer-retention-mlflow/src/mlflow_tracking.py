"""MLflow experiment logging utilities."""

from pathlib import Path
import mlflow
import mlflow.sklearn


def log_experiment(
    experiment_name: str,
    run_name: str,
    model,
    metrics: dict,
    params: dict | None = None,
    artifact_paths: list[str] | None = None,
    tags: dict | None = None,
):
    """Log model, metrics, parameters, artifacts, and tags to MLflow."""
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        if params:
            mlflow.log_params(params)

        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")

        if artifact_paths:
            for artifact_path in artifact_paths:
                path = Path(artifact_path)
                if path.exists():
                    mlflow.log_artifact(str(path))

        if tags:
            mlflow.set_tags(tags)

        run_id = run.info.run_id

    print(f"Run '{run_name}' logged under experiment '{experiment_name}'")
    print(f"MLflow run_id: {run_id}")
    return run_id
