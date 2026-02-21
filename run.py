import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    """Configure logger to write to both a file and stdout."""
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        fmt="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler
    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Console handler (stdout)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: str, logger: logging.Logger) -> dict:
    """Load and validate config.yaml. Returns config dict."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Invalid config file: expected a YAML mapping.")

    required_keys = {"seed", "window", "version"}
    missing = required_keys - config.keys()
    if missing:
        raise KeyError(f"Config is missing required keys: {missing}")

    # Type / range validation
    if not isinstance(config["seed"], int):
        raise TypeError(f"Config 'seed' must be an integer, got {type(config['seed'])}")
    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError(f"Config 'window' must be a positive integer, got {config['window']}")

    logger.info(
        f"Config loaded: seed={config['seed']}, "
        f"window={config['window']}, version={config['version']}"
    )
    return config


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """Load and validate the CSV file. Returns DataFrame."""
    path = Path(input_path)

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV file '{input_path}': {exc}") from exc

    if df.empty:
        raise ValueError(f"Input file is empty: {input_path}")

    if "close" not in df.columns:
        raise KeyError(
            f"Required column 'close' not found. "
            f"Available columns: {list(df.columns)}"
        )

    logger.info(f"Data loaded: {len(df)} rows")
    return df


# ---------------------------------------------------------------------------
# Pipeline logic
# ---------------------------------------------------------------------------

def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.Series:
    """Compute rolling mean of the 'close' column."""
    rolling_mean = df["close"].rolling(window=window, min_periods=1).mean()
    logger.info(f"Rolling mean calculated with window={window}")
    return rolling_mean


def generate_signals(df: pd.DataFrame, rolling_mean: pd.Series, logger: logging.Logger) -> pd.Series:
    """Generate buy/hold signals: 1 if close > rolling_mean, else 0."""
    signals = (df["close"] > rolling_mean).astype(int)
    logger.info("Signals generated")
    return signals


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def write_metrics(output_path: str, metrics: dict) -> None:
    """Write metrics dict to JSON file."""
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)


def write_error_output(output_path: str, version: str, error_message: str) -> None:
    """Write error JSON to output file (best-effort)."""
    error_payload = {
        "version": version,
        "status": "error",
        "error_message": error_message,
    }
    try:
        with open(output_path, "w") as f:
            json.dump(error_payload, f, indent=2)
    except Exception:
        pass  # If we can't write the error file, nothing we can do


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MLOps pipeline: rolling mean signal generator."
    )
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--output", required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path for log file")
    return parser.parse_args()


def main() -> int:
    start_time = time.time()
    args = parse_args()

    # Bootstrap logger before anything else
    logger = setup_logging(args.log_file)
    logger.info("Job started")

    version = "v1"   # fallback if config not yet loaded
    seed = None

    try:
        # ------------------------------------------------------------------
        # Step 1 – Load config
        # ------------------------------------------------------------------
        config = load_config(args.config, logger)
        version = str(config["version"])
        seed = int(config["seed"])
        window = int(config["window"])

        logger.info(
            f"Config verified: seed={seed}, window={window}, version={version}"
        )

        # ------------------------------------------------------------------
        # Step 2 – Set random seed for reproducibility
        # ------------------------------------------------------------------
        np.random.seed(seed)

        # ------------------------------------------------------------------
        # Step 3 – Load data
        # ------------------------------------------------------------------
        df = load_data(args.input, logger)
        rows_processed = len(df)

        # ------------------------------------------------------------------
        # Step 4 – Rolling mean
        # ------------------------------------------------------------------
        rolling_mean = compute_rolling_mean(df, window, logger)

        # ------------------------------------------------------------------
        # Step 5 – Signal generation
        # ------------------------------------------------------------------
        signals = generate_signals(df, rolling_mean, logger)

        # ------------------------------------------------------------------
        # Step 6 – Compute metrics
        # ------------------------------------------------------------------
        signal_rate = round(float(signals.mean()), 4)
        latency_ms = int((time.time() - start_time) * 1000)

        logger.info(
            f"Metrics: signal_rate={signal_rate}, rows_processed={rows_processed}"
        )

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }

        # ------------------------------------------------------------------
        # Step 7 – Write output
        # ------------------------------------------------------------------
        write_metrics(args.output, metrics)

        logger.info(f"Job completed successfully in {latency_ms}ms")

        # Print metrics to stdout as required by Docker spec
        print(json.dumps(metrics, indent=2))

        return 0  # success exit code

    except (FileNotFoundError, ValueError, KeyError, TypeError) as exc:
        error_msg = str(exc)
        try:
            logger.error(f"Pipeline error: {error_msg}")
        except Exception:
            pass
        write_error_output(args.output, version, error_msg)
        print(json.dumps({"version": version, "status": "error", "error_message": error_msg}, indent=2))
        return 1

    except Exception as exc:
        error_msg = f"Unexpected error: {exc}"
        try:
            logger.error(error_msg, exc_info=True)
        except Exception:
            pass
        write_error_output(args.output, version, error_msg)
        print(json.dumps({"version": version, "status": "error", "error_message": error_msg}, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())
