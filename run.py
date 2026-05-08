import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def setup_logger(log_file):
    logger = logging.getLogger("mlops_task")
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    logger.handlers.clear()
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    return logger


def write_metrics(output_path, metrics):
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=4)


def load_config(config_path):
    required_fields = ["seed", "window", "version"]

    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Invalid config structure")

    for field in required_fields:
        if field not in config:
            raise ValueError(f"Missing required config field: {field}")

    return config


def load_dataset(input_path):
    path = Path(input_path)

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if path.stat().st_size == 0:
        raise ValueError("Input CSV file is empty")

    try:
        # Read tab-separated file
        df = pd.read_csv(input_path, sep="\t")
    except Exception as e:
        raise ValueError(f"Invalid CSV format: {str(e)}")

    if df.empty:
        raise ValueError("Dataset contains no rows")

    # Sometimes first column still contains merged headers
    if len(df.columns) == 1 and "," in df.columns[0]:
        split_cols = df.columns[0].split(",")

        expanded = df.iloc[:, 0].str.split(",", expand=True)

        expanded.columns = split_cols

        df = expanded

    # Normalize column names
    df.columns = [col.strip().lower() for col in df.columns]

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Available columns: {df.columns.tolist()}"
        )

    return df


def main():
    parser = argparse.ArgumentParser(description="Minimal MLOps Batch Job")

    parser.add_argument("--input", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-file", required=True)

    args = parser.parse_args()

    logger = setup_logger(args.log_file)

    start_time = time.time()
    version = "unknown"

    logger.info("Job started")

    try:
        # Load config
        config = load_config(args.config)

        seed = config["seed"]
        window = config["window"]
        version = config["version"]

        np.random.seed(seed)

        logger.info(
            f"Config loaded successfully | seed={seed}, window={window}, version={version}"
        )

        # Load dataset
        df = load_dataset(args.input)

        logger.info(f"Rows loaded: {len(df)}")

        # Ensure numeric close column
        df["close"] = pd.to_numeric(df["close"], errors="coerce")

        # Drop invalid close values
        df = df.dropna(subset=["close"])

        logger.info("Computing rolling mean")

        df["rolling_mean"] = (
            df["close"]
            .rolling(window=window)
            .mean()
        )

        logger.info("Generating signals")

        # NaN rolling means produce signal 0
        df["signal"] = np.where(
            df["close"] > df["rolling_mean"],
            1,
            0
        )

        signal_rate = float(df["signal"].mean())

        latency_ms = int((time.time() - start_time) * 1000)

        metrics = {
            "version": version,
            "rows_processed": int(len(df)),
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success"
        }

        write_metrics(args.output, metrics)

        logger.info(f"Metrics summary: {metrics}")
        logger.info("Job completed successfully")

        print(json.dumps(metrics, indent=4))

        sys.exit(0)

    except Exception as e:
        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": str(e)
        }

        write_metrics(args.output, error_metrics)

        logger.exception(f"Job failed: {str(e)}")

        print(json.dumps(error_metrics, indent=4))

        sys.exit(1)


if __name__ == "__main__":
    main()