"""
Dataset ingestion and verification module for IBM Telco Customer Churn.
Downloads the dataset from canonical source, verifies integrity, and saves to data/raw.
"""

import sys
import logging
from pathlib import Path
import requests
import pandas as pd

from src.config import (
    RAW_DATA_PATH,
    PRIMARY_DATASET_URL,
    BACKUP_DATASET_URL,
    TARGET_COL,
    ID_COL,
    NUMERICAL_COLS,
    CATEGORICAL_COLS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

EXPECTED_ROWS = 7043
EXPECTED_COLS = 21


def download_dataset(force: bool = False) -> Path:
    """
    Downloads the Telco Customer Churn dataset if not already present or if forced.
    Returns the path to the downloaded dataset.
    """
    if RAW_DATA_PATH.exists() and not force:
        logger.info(f"Dataset already present at {RAW_DATA_PATH}. Skipping download.")
        return RAW_DATA_PATH

    urls = [PRIMARY_DATASET_URL, BACKUP_DATASET_URL]
    content = None

    for url in urls:
        try:
            logger.info(f"Attempting download from: {url}")
            response = requests.get(url, timeout=30)
            if response.status_code == 200 and len(response.content) > 10000:
                content = response.content
                logger.info(f"Successfully downloaded {len(content)} bytes from {url}")
                break
            else:
                logger.warning(f"Unexpected response status {response.status_code} from {url}")
        except Exception as e:
            logger.warning(f"Failed to fetch from {url}: {e}")

    if content is None:
        raise RuntimeError("Failed to download dataset from all configured mirror URLs.")

    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RAW_DATA_PATH, "wb") as f:
        f.write(content)

    logger.info(f"Dataset saved to: {RAW_DATA_PATH}")
    return RAW_DATA_PATH


def verify_dataset(file_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """
    Verifies the integrity, dimensions, and schema of the downloaded dataset.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {file_path}")

    df = pd.read_csv(file_path)
    logger.info(f"Dataset loaded. Dimensions: {df.shape[0]} rows, {df.shape[1]} columns")

    if df.shape[0] != EXPECTED_ROWS:
        logger.warning(
            f"Row count {df.shape[0]} differs from expected {EXPECTED_ROWS}. Validating structure..."
        )

    if df.shape[1] != EXPECTED_COLS:
        raise ValueError(
            f"Column count {df.shape[1]} does not match expected {EXPECTED_COLS}."
        )

    expected_cols = {ID_COL, TARGET_COL} | set(NUMERICAL_COLS) | set(CATEGORICAL_COLS)
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns from dataset: {missing}")

    churn_distribution = df[TARGET_COL].value_counts(dropna=False).to_dict()
    logger.info(f"Target '{TARGET_COL}' distribution: {churn_distribution}")

    logger.info("Dataset verification: PASSED.")
    return df


def main(argv: list[str] | None = None) -> Path:
    """CLI entrypoint for dataset ingestion and verification."""
    args = sys.argv[1:] if argv is None else argv
    force_download = "--force" in args
    path = download_dataset(force=force_download)
    verify_dataset(path)
    return path


if __name__ == "__main__":
    main()
