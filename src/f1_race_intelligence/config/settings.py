"""Application configuration.

Configuration is layered, in increasing priority:

1. Defaults defined on the pydantic models below.
2. ``configs/config.yaml`` (or the file pointed to by ``F1_CONFIG_PATH``).
3. Environment variables (optionally loaded from a local ``.env`` file),
   which override specific YAML values. This is what lets the same code
   run locally and later inside a container/CI job without editing YAML.

Nothing in the rest of the codebase should read ``config.yaml`` or
``os.environ`` directly: everything goes through :func:`load_settings`,
which returns a validated, typed :class:`AppSettings` object.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Union

import yaml
from pydantic import BaseModel, Field, model_validator

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - python-dotenv is a declared dependency
    load_dotenv = None


class TimeoutSettings(BaseModel):
    """HTTP timeout configuration, in seconds."""

    connect: float = 5.0
    read: float = 30.0


class RateLimitSettings(BaseModel):
    """Client-side rate limit configuration, matching OpenF1's published limits."""

    requests_per_second: float = 3.0
    requests_per_minute: float = 30.0


class RetrySettings(BaseModel):
    """Retry configuration for transient errors.

    ``max_attempts`` is the total number of tries (including the first one),
    not the number of retries. ``max_attempts=3`` means 1 initial attempt
    plus up to 2 retries.
    """

    max_attempts: int = 3
    backoff_factor: float = 1.0


class OpenF1Settings(BaseModel):
    """Everything :class:`~f1_race_intelligence.ingestion.client.BaseAPIClient` needs."""

    base_url: str = "https://api.openf1.org/v1"
    timeout: TimeoutSettings = Field(default_factory=TimeoutSettings)
    rate_limit: RateLimitSettings = Field(default_factory=RateLimitSettings)
    retry: RetrySettings = Field(default_factory=RetrySettings)


class LoggingSettings(BaseModel):
    """Logging configuration.

    Logs always go to stdout, which is what a container runtime collects.
    ``file_path`` adds a local log file for development; nothing in the
    pipeline depends on it existing.
    """

    level: str = "INFO"
    json_format: bool = True
    file_path: Optional[str] = None


class StorageSettings(BaseModel):
    """Where the pipeline's data lives.

    Credentials never belong here. On AWS the S3 client resolves them from
    the IAM role of the task or job running the container; locally, from
    the standard AWS credential chain.
    """

    backend: Literal["local", "s3"] = "local"
    """``local`` writes files; ``s3`` writes objects to ``bucket``."""

    layout: Literal["auto", "legacy", "lake"] = "auto"
    """Which path contract to use (see :mod:`f1_race_intelligence.storage.layout`).

    ``auto`` keeps the historical tree (``legacy``) on local storage and uses
    the data lake contract (``lake``) on S3. The legacy layout honours the
    per-stage paths below; the lake layout has fixed layer names.
    """

    local_root: Optional[str] = None
    """Directory local keys are resolved against. Defaults to the working
    directory for the legacy layout and to ``data/lake`` for the lake layout."""

    bucket: Optional[str] = None
    prefix: str = ""
    """Key prefix inside the bucket, so one bucket can hold several environments."""

    region: Optional[str] = None
    endpoint_url: Optional[str] = None
    """Only for S3-compatible endpoints such as LocalStack or MinIO."""

    @model_validator(mode="after")
    def _s3_needs_a_bucket(self) -> "StorageSettings":
        if self.backend == "s3" and not self.bucket:
            raise ValueError("storage.backend is 's3' but storage.bucket is empty (set F1_STORAGE_BUCKET)")
        if self.bucket and ("/" in self.bucket or self.bucket.startswith("s3:")):
            raise ValueError(f"storage.bucket must be a bare bucket name, got {self.bucket!r}")
        return self


class HistoricalExtractionSettings(BaseModel):
    """What the historical extraction pipeline should download.

    This is *data selection policy*, deliberately kept out of the ingestion
    layer: ``F1Client`` knows how to call OpenF1, this says what to ask it
    for. Changing years, session types, endpoints or the output location
    must never require a code change.

    ``session_types`` is matched (case-insensitively) against OpenF1's
    ``session_name`` *or* ``session_type`` field, so both ``"Race"`` and
    coarser values like ``"Practice"`` work. An empty list means "keep
    every session".
    """

    years: List[int] = Field(default_factory=list)
    session_types: List[str] = Field(default_factory=lambda: ["Race"])
    endpoints: List[str] = Field(default_factory=list)
    output_path: str = "data/raw"
    manifest_path: str = "data/manifests"
    overwrite: bool = False


class ValidationSettings(BaseModel):
    """How the extracted raw data should be judged.

    Only the knobs that change a verdict live here. Everything about *what*
    a field may contain is described per endpoint in
    :mod:`f1_race_intelligence.validation.specs`, where it can be justified
    next to the measurement that produced it.
    """

    raw_path: str = "data/raw"
    manifest_path: str = "data/manifests"
    report_path: str = "data/validation"

    fail_on_error: bool = True
    """An ERROR finding makes the run FAIL. Turn off to downgrade it to WARNING."""

    missing_value_threshold: float = 0.5
    """Null ratio above which a nullable field is reported as a WARNING."""

    max_records_per_file: Optional[int] = None
    """Inspect only the first N records of each file.

    ``None`` — the default — validates everything, and is the only mode
    whose result describes the dataset as a whole. Setting a value turns
    the run into a deterministic quick check: the report then says it was
    sampled, how much was inspected, and that the outcome is not
    exhaustive.
    """

    use_manifest: bool = True
    """Read the extraction manifest to explain why data is missing."""

    write_csv: bool = False
    """Also write the findings as a flat CSV, for triage in a spreadsheet."""

    enabled_rules: List[str] = Field(
        default_factory=lambda: [
            "structure",
            "schema",
            "types",
            "values",
            "missing_values",
            "duplicates",
            "temporal",
            "identifiers",
            "coverage",
        ]
    )


class ConsolidationSettings(BaseModel):
    """How the validated raw data is assembled into the lap dataset."""

    raw_path: str = "data/raw"
    output_path: str = "data/processed/lap_dataset"
    report_path: str = "data/consolidation"
    validation_path: str = "data/validation"

    years: List[int] = Field(default_factory=list)
    """Seasons to consolidate. Empty means everything found in the raw tree."""

    session_keys: List[int] = Field(default_factory=list)
    """Specific sessions to consolidate. Empty means all of them."""

    require_validation_pass: bool = False
    """Refuse to consolidate unless the latest validation run came back PASS.

    Off by default: a handful of impossible telemetry samples should not
    block an otherwise sound dataset. The validation verdict is recorded in
    the consolidation report either way, so a dataset built on data that
    failed validation always says so.
    """

    weather_tolerance_seconds: float = 120.0
    """How far back a lap may reach for the last weather reading.

    Readings arrive every 60 seconds; two cadences leaves room for one
    missed reading without pulling in conditions from far away.
    """

    overwrite: bool = False
    """Rebuild sessions whose output file already exists."""


class FeatureSettings(BaseModel):
    """How the consolidated laps become a modelling dataset.

    Only knobs that change the dataset live here. Which columns are features
    and why is described in
    :mod:`f1_race_intelligence.features.selection`, next to the evidence for
    each decision.
    """

    input_path: str = "data/processed/lap_dataset"
    output_path: str = "data/features/lap_features"
    report_path: str = "data/features/reports"

    years: List[int] = Field(default_factory=list)
    session_keys: List[int] = Field(default_factory=list)

    rolling_windows: List[int] = Field(default_factory=lambda: [3, 5])
    """Trailing windows, in laps, ending at the current lap."""

    correlation_alert_threshold: float = 0.99
    """Report any feature correlating with the target at or above this.

    A diagnostic only: a high correlation is a reason to look, not proof of
    leakage, so nothing is dropped automatically.
    """

    fail_on_leakage: bool = True
    """Refuse to write a session whose anti-leakage checks failed."""

    overwrite: bool = False


class ModelingSettings(BaseModel):
    """How the feature dataset becomes train/validation/test artifacts.

    Everything that decides what a model will see lives here rather than in
    code, so a different split or a different imputation is a configuration
    change and the report records exactly which one produced a dataset.
    """

    input_path: str = "data/features/lap_features"
    output_path: str = "data/modeling"
    report_path: str = "data/modeling/reports"

    years: List[int] = Field(default_factory=list)
    session_keys: List[int] = Field(default_factory=list)

    split_strategy: str = "fraction"
    """How races are handed to the splits.

    * ``fraction`` cuts the chronological list of races by proportion.
    * ``years`` assigns whole seasons through the lists below.
    * ``train_years_then_split`` gives the seasons in ``train_years`` to
      training and cuts whatever remains into validation and test.
    """

    validation_share_of_remainder: float = 0.5
    """For ``train_years_then_split``: how much of what is left goes to validation.

    The rest becomes test, so test always sits after validation in time.
    With an odd number of races the extra one goes to validation.
    """

    train_fraction: float = 0.6
    validation_fraction: float = 0.2
    """Test takes whatever remains, so the three always sum to the history."""

    train_years: List[int] = Field(default_factory=list)
    validation_years: List[int] = Field(default_factory=list)
    test_years: List[int] = Field(default_factory=list)

    min_sessions_per_split: int = 3
    """Below this a split is reported as too thin to evaluate anything.

    A warning, not an error: the pipeline still runs on a small history so
    it can be validated technically, but the report says the numbers are
    not an evaluation.
    """

    numeric_imputation: str = "median"
    """Learned from the training races only. The median resists the outliers
    that pit laps and safety cars put into lap times."""

    add_missing_indicators: bool = True
    """Keep a column recording that a value was absent.

    Missing here carries meaning — a lapped car has no gap, a first lap has
    no previous lap — and imputing without a marker would erase it.
    """

    scale_numeric: bool = True
    """Standardize numeric features using training statistics only.

    Needed by distance- and gradient-based models and harmless to trees,
    which is why it is on by default; turn it off if the chosen model makes
    it pointless.
    """

    random_seed: int = 42
    """Recorded for reproducibility. Nothing in this stage is random today."""

    fail_on_leakage: bool = True
    """Refuse to write anything when a blocking guard fails."""


DEFAULT_LINEAR_REGISTERED_MODEL_NAME = "f1-next-lap-linear-regression"
DEFAULT_MLP_REGISTERED_MODEL_NAME = "f1-next-lap-mlp"


class MLPSettings(BaseModel):
    """Hyperparameters for the M7 PyTorch CPU-only tabular MLP."""

    registered_model_name: Optional[str] = None
    hidden_dims: List[int] = Field(default_factory=lambda: [64, 32])
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0, allow_inf_nan=False)
    learning_rate: float = Field(default=1e-3, gt=0.0, allow_inf_nan=False)
    weight_decay: float = Field(default=1e-4, ge=0.0, allow_inf_nan=False)
    batch_size: int = Field(default=64, ge=1)
    max_epochs: int = Field(default=100, ge=1)
    early_stopping_patience: int = Field(default=10, ge=1)
    min_delta: float = Field(default=1e-4, ge=0.0, allow_inf_nan=False)
    loss: Literal["huber", "mse"] = "huber"
    scale_target: bool = True
    target_mode: Literal["absolute", "delta"] = "delta"
    target_scaling: Literal["standard", "robust"] = "robust"
    feature_mode: Literal["encoded", "relative"] = "relative"
    input_clip: Optional[float] = Field(default=5.0, gt=0.0, allow_inf_nan=False)
    max_train_lap_seconds: Optional[float] = Field(default=300.0, gt=0.0, allow_inf_nan=False)
    lr_scheduler: Literal["none", "reduce_on_plateau"] = "reduce_on_plateau"
    lr_scheduler_factor: float = Field(default=0.5, gt=0.0, lt=1.0, allow_inf_nan=False)
    lr_scheduler_patience: int = Field(default=5, ge=1)
    lr_scheduler_min_lr: float = Field(default=1e-6, ge=0.0, allow_inf_nan=False)
    compute_permutation_importance: bool = True
    permutation_importance_repeats: int = Field(default=5, ge=1)
    permutation_importance_top_k: int = Field(default=10, ge=1)

    @model_validator(mode="after")
    def _validate_mlp_settings(self) -> "MLPSettings":
        if not self.hidden_dims or any(dim <= 0 for dim in self.hidden_dims):
            raise ValueError(
                f"training.mlp.hidden_dims must contain at least one positive integer, got {self.hidden_dims!r}"
            )
        if self.registered_model_name is not None and not self.registered_model_name.strip():
            raise ValueError("training.mlp.registered_model_name must be a non-empty string when set")
        return self


class TrainingSettings(BaseModel):
    """Local tracking and report locations for M7 training runs."""

    m6_report_path: Optional[str] = None
    tracking_db_path: str = "data/mlflow/tracking.db"
    artifact_path: str = "data/mlflow/artifacts"
    output_path: str = "data/modeling/training/reports"
    experiment_name: str = "f1-race-intelligence"
    model_type: Literal["linear_regression", "mlp"] = "linear_regression"
    registered_model_name: str = DEFAULT_LINEAR_REGISTERED_MODEL_NAME
    mlp: MLPSettings = Field(default_factory=MLPSettings)

    @model_validator(mode="after")
    def _validate_registered_model_name(self) -> "TrainingSettings":
        if not self.registered_model_name.strip():
            raise ValueError("training.registered_model_name must be a non-empty string")
        return self

    def effective_registered_model_name(self, model_type: Optional[str] = None) -> str:
        """Resolve the MLflow registered model name for ``model_type``."""
        selected = self.model_type if model_type is None else model_type
        if selected == "linear_regression":
            return self.registered_model_name
        if selected == "mlp":
            if self.mlp.registered_model_name is not None:
                return self.mlp.registered_model_name
            if self.registered_model_name != DEFAULT_LINEAR_REGISTERED_MODEL_NAME:
                return self.registered_model_name
            return DEFAULT_MLP_REGISTERED_MODEL_NAME
        raise ValueError(
            f"Unsupported training model_type {selected!r}; expected 'linear_regression' or 'mlp'"
        )


class RaceModelSettings(BaseModel):
    """The in-race position forecaster (M7): what it trains on and how it is scored.

    The model is described in ``docs/f1-model-math.md`` (pace prior §3.3, sampler
    §4.3, events §5–7). Every number here is a modelling choice that the
    training report records, so a retrain with different settings is
    traceable.
    """

    raw_path: str = "data/raw"
    """Legacy-layout root of the raw tree (the lake layout ignores it)."""

    output_path: str = "data/models/m7"
    """Legacy-layout root for model versions, reports and forecasts."""

    years: List[int] = Field(default_factory=lambda: [2023, 2024, 2025])
    train_years: List[int] = Field(default_factory=lambda: [2023, 2024])
    validation_until: str = "2025-08-01"
    """Races after ``train_years`` and before this date are validation."""
    test_until: str = "2026-01-01"
    """Races from ``validation_until`` up to (not including) this date are the test set.

    Fixed dates, not a share of the remaining races, so adding later seasons
    never moves a test race into validation. Races after it are ``future``:
    usable by ``m7-update`` and live forecasts, never by any evaluation.
    """

    test_sealed: bool = True
    """While True, nothing reads a test race: training, validation, update and
    forecasts skip them before their raw files are opened. The only way in is
    ``m7-evaluate --split test --unseal-test``, which is recorded in a ledger
    and refused a second time. Set False only after the final test report,
    to let production updates use every race."""

    exclude_races: List[str] = Field(default_factory=lambda: ["2025 Miami Gardens"])
    """``"<year> <location>"`` of races left out entirely (2025 Miami: laps 2–25 missing at source)."""

    burn_in_races: int = 6
    """First races the season filter runs through without adding likelihood."""

    # level 1 (laps)
    free_air_seconds: float = 1.5
    slow_lap_factor: float = 1.04
    min_clean_laps: int = 5
    ridge_sigma: float = 0.4
    compound_offset_prior_sd: float = 1.0
    compound_slope_prior_sd: float = 0.1

    # level 2 (races)
    fit_rho: bool = False
    """Fit ρ_in/ρ_season. False keeps the random walk chosen in math note §3.3 (xi)."""
    initial_team_variance: float = 0.25
    initial_driver_variance: float = 0.05
    quali_max_abs_pct: float = 4.0

    # events and forecast
    k_fractions: List[float] = Field(default_factory=lambda: [0.1, 0.25, 0.5, 0.75, 0.9])
    """Forecast moments as fractions of race distance; the evaluation reports each bucket."""
    scenarios: int = 4000
    """Monte Carlo draws per forecast. Cell SE ≤ 0.5/√S."""
    restart_gap_seconds: float = 0.8
    """Gap per position in the queue at a safety-car restart."""
    pit_under_sc_probability: float = 0.7
    pit_under_vsc_probability: float = 0.4
    noise_scales: List[float] = Field(default_factory=lambda: [1.0, 1.5, 2.0, 3.0])
    """Candidates for the lap-noise multiplier, chosen on training races by RPS."""
    noise_scale_per_phase: bool = False
    """Choose one multiplier per k-bucket instead of one for the whole race."""
    calibration_races: int = 16
    """Training races (the latest ones) used to pick the noise multiplier."""
    random_seed: int = 42

    # promotion & optional local MLflow tracking
    promote_requires_beating: str = "persist"
    """Baseline the candidate must beat on validation mean RPS before it becomes ``latest``."""
    log_mlflow: bool = False
    """Log evaluation metrics, artifacts and pyfunc version to local MLflow (requires ``training`` extra)."""
    registered_model_name: str = "f1-race-position-model"
    """Model Registry name used when ``log_mlflow`` or ``--log-mlflow`` is enabled."""


class AppSettings(BaseModel):
    """Top-level application settings."""

    environment: Literal["local", "aws"] = "local"
    """Where the pipeline runs. ``aws`` loads ``config.aws.yaml`` on top of the
    base file and requires S3 storage, because a container's disk does not
    outlive the job."""

    storage: StorageSettings = Field(default_factory=StorageSettings)
    openf1: OpenF1Settings = Field(default_factory=OpenF1Settings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    historical_extraction: HistoricalExtractionSettings = Field(default_factory=HistoricalExtractionSettings)
    validation: ValidationSettings = Field(default_factory=ValidationSettings)
    consolidation: ConsolidationSettings = Field(default_factory=ConsolidationSettings)
    features: FeatureSettings = Field(default_factory=FeatureSettings)
    modeling: ModelingSettings = Field(default_factory=ModelingSettings)
    training: TrainingSettings = Field(default_factory=TrainingSettings)
    race_model: RaceModelSettings = Field(default_factory=RaceModelSettings)

    @model_validator(mode="after")
    def _aws_runs_on_object_storage(self) -> "AppSettings":
        if self.environment == "aws" and self.storage.backend != "s3":
            raise ValueError("environment 'aws' requires storage.backend 's3'")
        return self


# src/f1_race_intelligence/config/settings.py -> parents[3] is the repo root.
# Only true for a source checkout: an installed package has no configs/ next
# to it, which is why the container sets F1_CONFIG_PATH.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "config.yaml"


_TRUE_VALUES = {"1", "true", "yes"}


class ConfigFileNotFoundError(FileNotFoundError):
    """The base configuration file is missing.

    Running on model defaults instead would look like success while doing
    nothing (no years, no endpoints), so a missing file is always an error.
    A :class:`FileNotFoundError`, hence an :class:`OSError`: the CLI reports
    it as invalid configuration (exit code 2).
    """

    def __init__(self, path: Path, source: str) -> None:
        self.path = path
        self.source = source
        super().__init__(
            f"Configuration file not found: {path} (from {source}). "
            "Point F1_CONFIG_PATH (or --config) at an existing config.yaml; "
            "in the container image it is /app/configs/config.yaml. "
            "An empty file is valid and means 'all defaults'."
        )


def _deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> Dict[str, Any]:
    """Merge ``overlay`` into ``base``: nested sections merge, everything else is replaced."""
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def resolve_config_path(config_path: Optional[Union[str, Path]] = None) -> Path:
    """The base configuration file to read, which must exist.

    Priority: the ``config_path`` argument (``--config``), then
    ``F1_CONFIG_PATH``, then the repository's ``configs/config.yaml``. An
    empty ``F1_CONFIG_PATH`` counts as unset, like the other variables.

    Raises:
        ConfigFileNotFoundError: the chosen path is not a file.
    """
    env_path = (os.getenv("F1_CONFIG_PATH") or "").strip()
    if config_path:
        path, source = Path(config_path), "the config_path argument (--config)"
    elif env_path:
        path, source = Path(env_path), "F1_CONFIG_PATH"
    else:
        path, source = DEFAULT_CONFIG_PATH, "the default location; F1_CONFIG_PATH is not set"
    if not path.is_file():
        raise ConfigFileNotFoundError(path, source)
    return path


def overlay_path(config_path: Path, environment: str) -> Path:
    """``configs/config.yaml`` + ``aws`` -> ``configs/config.aws.yaml``."""
    return config_path.with_name(f"{config_path.stem}.{environment}{config_path.suffix}")


def _apply_env_overrides(raw: dict) -> dict:
    """Apply environment variable overrides on top of the raw YAML dict.

    This is intentionally a small, explicit allowlist rather than a generic
    "flatten env vars into config" mechanism, so it stays predictable.
    """
    openf1 = raw.setdefault("openf1", {})

    if base_url := os.getenv("OPENF1_BASE_URL"):
        openf1["base_url"] = base_url

    if rps := os.getenv("OPENF1_RATE_LIMIT_RPS"):
        openf1.setdefault("rate_limit", {})["requests_per_second"] = float(rps)

    if rpm := os.getenv("OPENF1_RATE_LIMIT_RPM"):
        openf1.setdefault("rate_limit", {})["requests_per_minute"] = float(rpm)

    if max_attempts := os.getenv("OPENF1_RETRY_MAX_ATTEMPTS"):
        openf1.setdefault("retry", {})["max_attempts"] = int(max_attempts)

    logging_cfg = raw.setdefault("logging", {})
    if log_level := os.getenv("LOG_LEVEL"):
        logging_cfg["level"] = log_level

    if log_file := os.getenv("F1_LOG_FILE"):
        logging_cfg["file_path"] = log_file

    if environment := os.getenv("F1_ENVIRONMENT"):
        raw["environment"] = environment.strip().lower()

    storage = raw.setdefault("storage", {})
    for variable, key in (
        ("F1_STORAGE_BACKEND", "backend"),
        ("F1_STORAGE_LAYOUT", "layout"),
        ("F1_STORAGE_LOCAL_ROOT", "local_root"),
        ("F1_STORAGE_BUCKET", "bucket"),
        ("F1_STORAGE_PREFIX", "prefix"),
        ("F1_STORAGE_REGION", "region"),
        ("F1_STORAGE_ENDPOINT_URL", "endpoint_url"),
    ):
        if (value := os.getenv(variable)) and value.strip():
            storage[key] = value.strip()

    extraction = raw.setdefault("historical_extraction", {})
    if years := os.getenv("F1_EXTRACTION_YEARS"):
        extraction["years"] = [int(year) for year in years.split(",") if year.strip()]

    if overwrite := os.getenv("F1_EXTRACTION_OVERWRITE"):
        extraction["overwrite"] = overwrite.strip().lower() in _TRUE_VALUES

    if output_path := os.getenv("F1_EXTRACTION_OUTPUT_PATH"):
        extraction["output_path"] = output_path

    validation = raw.setdefault("validation", {})
    if raw_path := os.getenv("F1_VALIDATION_RAW_PATH"):
        validation["raw_path"] = raw_path

    if max_records := os.getenv("F1_VALIDATION_MAX_RECORDS"):
        validation["max_records_per_file"] = int(max_records)

    if fail_on_error := os.getenv("F1_VALIDATION_FAIL_ON_ERROR"):
        validation["fail_on_error"] = fail_on_error.strip().lower() in _TRUE_VALUES

    return raw


def load_settings(
    config_path: Optional[Union[str, Path]] = None,
    *,
    overrides: Optional[Mapping[str, Any]] = None,
) -> AppSettings:
    """Load and validate application settings.

    Layers, lowest priority first: model defaults, the base YAML file, the
    environment overlay (``config.<environment>.yaml`` next to it, when the
    environment is not ``local`` and that file exists), environment
    variables, and finally ``overrides`` — which is how a command-line flag
    wins over everything else.

    Args:
        config_path: Optional explicit path to a YAML config file. If not
            given, uses ``F1_CONFIG_PATH`` if set, otherwise
            ``configs/config.yaml`` at the repo root. Whichever is chosen
            must exist (an empty file means "all defaults").
        overrides: Nested values applied last, e.g.
            ``{"storage": {"backend": "s3", "bucket": "my-bucket"}}``.

    Returns:
        A validated :class:`AppSettings` instance.

    Raises:
        ConfigFileNotFoundError: the base configuration file does not exist.
    """
    if load_dotenv is not None:
        load_dotenv()

    path = resolve_config_path(config_path)
    raw = _read_yaml(path)

    # The environment decides which overlay to read, so resolve it first.
    environment = (overrides or {}).get("environment") or os.getenv("F1_ENVIRONMENT") or raw.get("environment") or "local"
    environment = str(environment).strip().lower()
    # The overlay is optional: F1_STORAGE_* can supply what it would, and an
    # incomplete result still fails validation (aws requires s3 and a bucket).
    overlay = overlay_path(path, environment)
    if environment != "local" and overlay.is_file():
        raw = _deep_merge(raw, _read_yaml(overlay))

    raw = _apply_env_overrides(raw)
    if overrides:
        raw = _deep_merge(raw, overrides)
    return AppSettings.model_validate(raw)
