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
# Logging
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_pipeline")

    if logger.hasHandlers():
        logger.handlers.clear()

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(config_path: str, logger: logging.Logger) -> dict:
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Invalid config format")

    required = {"seed", "window", "version"}
    missing = required - config.keys()
    if missing:
        raise KeyError(f"Missing config keys: {missing}")

    if not isinstance(config["seed"], int):
        raise TypeError("seed must be int")

    if not isinstance(config["window"], int) or config["window"] < 1:
        raise ValueError("window must be positive int")

    logger.info(
        f"Config loaded: seed={config['seed']}, "
        f"window={config['window']}, version={config['version']}"
    )

    return config


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Invalid CSV file: {e}")

    if df.empty:
        raise ValueError("Dataset is empty")

    if "close" not in df.columns:
        raise KeyError("Missing 'close' column")

    logger.info(f"Data loaded: {len(df)} rows")

    return df


# ---------------------------------------------------------------------------
# Core Logic
# ---------------------------------------------------------------------------

def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.Series:
    rolling_mean = df["close"].rolling(window=window).mean()
    logger.info(f"Rolling mean computed with window={window}")
    return rolling_mean


def generate_signals(df: pd.DataFrame, rolling_mean: pd.Series, logger: logging.Logger) -> pd.Series:
    signals = (df["close"] > rolling_mean).astype(int)
    logger.info("Signals generated")
    return signals


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_metrics(path: str, metrics: dict):
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)


def write_error(path: str, version: str, message: str):
    error_payload = {
        "version": version,
        "status": "error",
        "error_message": message,
    }
    try:
        with open(path, "w") as f:
            json.dump(error_payload, f, indent=2)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Rolling Mean Signal Pipeline")
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-file", required=True, dest="log_file")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    start_time = time.time()
    args = parse_args()

    logger = setup_logging(args.log_file)
    logger.info("Job started")

    version = "v1"

    try:
        # ---------------- CONFIG ----------------
        config = load_config(args.config, logger)
        version = str(config["version"])
        seed = int(config["seed"])
        window = int(config["window"])

        np.random.seed(seed)

        # ---------------- DATA ----------------
        df = load_data(args.input, logger)
        rows_processed = len(df)   # IMPORTANT: total dataset size

        # ---------------- PROCESSING ----------------
        rolling_mean = compute_rolling_mean(df, window, logger)

        # Only compute signals where rolling mean is valid
        valid_mask = rolling_mean.notna()

        signals = generate_signals(
            df[valid_mask],
            rolling_mean[valid_mask],
            logger
        )

        signal_rate = round(float(signals.mean()), 4)

        # ---------------- METRICS ----------------
        latency_ms = int((time.time() - start_time) * 1000)

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }

        write_metrics(args.output, metrics)

        logger.info(f"Metrics: {metrics}")
        logger.info("Job finished successfully")

        print(json.dumps(metrics, indent=2))

        return 0

    except Exception as e:
        error_msg = str(e)

        try:
            logger.error(error_msg)
        except Exception:
            pass

        write_error(args.output, version, error_msg)

        print(json.dumps({
            "version": version,
            "status": "error",
            "error_message": error_msg
        }, indent=2))

        return 1


if __name__ == "__main__":
    sys.exit(main())