"""MLflow logging, with one shape for every run.

The brief asks for every run to be logged with method, split, adapter rank and
seed, and for results tables to be generated from the log rather than typed by
hand. This module exists so all three tracks log the same field names, because
a comparison table assembled from runs that named things differently is worse
than no table.

Colab sessions die, so the tracking store lives on Drive next to the data:

    from variantlens import tracking
    tracking.setup()                       # defaults to the Drive data folder
    tracking.log_run(
        method="zero_shot_esm2_35M",
        split="position",
        metrics=metrics,                   # from evaluation.summarise()
        seed=0,
    )

Later, for the report:

    runs = tracking.load_runs()
    evaluation.comparison_table(runs.to_dict("records"))

If MLflow is not installed the calls fall back to appending a row to a CSV in
the same folder, so a dead install never costs you a result.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DEFAULT_DIR = Path("/content/drive/MyDrive/VariantLens/data")
EXPERIMENT = "variantlens"

# Parameters every run records, whatever the method. None is fine; a missing
# key is not, because it makes two runs incomparable in the final table.
RUN_PARAMS = ("method", "split", "model", "adapter_rank", "seed", "n_train")

_state: dict = {"dir": None, "mlflow": None}


def setup(data_dir: str | Path = DEFAULT_DIR, experiment: str = EXPERIMENT):
    """Point tracking at a folder. Call once per notebook."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    _state["dir"] = data_dir

    try:
        import mlflow
    except ImportError:
        _state["mlflow"] = None
        print(f"mlflow not installed; runs will append to {data_dir / 'runs.csv'}")
        return None

    # MLflow 3 refuses a plain `file:` store ("maintenance mode") and tells you
    # to use a database backend, so we ask for SQLite in the same folder. One
    # file, no server, and it still works on older MLflow.
    uri = f"sqlite:///{data_dir / 'mlflow.db'}"
    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment)
    except Exception as e:  # noqa: BLE001 - any backend failure falls back to CSV
        _state["mlflow"] = None
        print(f"mlflow unavailable ({type(e).__name__}); "
              f"runs will append to {data_dir / 'runs.csv'}")
        return None

    _state["mlflow"] = mlflow
    print(f"mlflow tracking at {uri}, experiment {experiment!r}")
    return mlflow


def log_run(
    method: str,
    split: str,
    metrics: dict,
    model: str | None = None,
    adapter_rank: int | None = None,
    seed: int | None = None,
    n_train: int | None = None,
    **extra_params,
) -> None:
    """Log one run: its parameters, its metrics, and when it happened.

    `metrics` is what `evaluation.summarise()` returns. Non-numeric entries in
    it (such as `method` and `split`) are recorded as parameters instead, since
    MLflow metrics must be numbers.
    """
    if _state["dir"] is None:
        setup()

    params = {
        "method": method,
        "split": split,
        "model": model,
        "adapter_rank": adapter_rank,
        "seed": seed,
        "n_train": n_train,
        **extra_params,
    }
    numeric, textual = {}, {}
    for key, value in metrics.items():
        if key in ("method", "split"):
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            numeric[key] = float(value)
        else:
            textual[key] = value
    params.update(textual)

    _append_csv(params, numeric)

    mlflow = _state["mlflow"]
    if mlflow is None:
        return
    with mlflow.start_run():
        mlflow.log_params({k: ("" if v is None else v) for k, v in params.items()})
        # NaNs are real results here (an AUC we could not compute), but MLflow
        # will not store them, so they stay in the CSV only.
        mlflow.log_metrics({k: v for k, v in numeric.items() if v == v})


def load_runs() -> pd.DataFrame:
    """Every run logged so far, newest last. Use this to build the tables."""
    path = _csv_path()
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _csv_path() -> Path:
    if _state["dir"] is None:
        setup()
    return Path(_state["dir"]) / "runs.csv"


def _append_csv(params: dict, metrics: dict) -> None:
    """Append one flat row. The CSV is the fallback and the NaN-safe record."""
    row = {"logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    row.update({k: _flatten(v) for k, v in params.items()})
    row.update(metrics)

    path = _csv_path()
    frame = pd.DataFrame([row])
    if path.exists():
        existing = pd.read_csv(path)
        frame = pd.concat([existing, frame], ignore_index=True)
    frame.to_csv(path, index=False)


def _flatten(value):
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value)
    return value
