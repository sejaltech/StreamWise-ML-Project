"""
Synthetic dataset generator for Case Study No. 114:
Course Stream Recommender with MLP Classifier.

Generates 600 academically plausible student records across Science,
Commerce, and Humanities with natural variation and overlapping profiles.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from src import (
    DATA_PATH,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    STREAM_CLASSES,
    TARGET_COLUMN,
)

TOTAL_RECORDS = 600

# Subject mean/std profiles per stream: (mean, std)
# Order: Mathematics, Science, English, Social_Studies, Accountancy_Basics
TYPICAL_PROFILES = {
    "Science": [(79, 10), (81, 10), (68, 12), (62, 12), (59, 13)],
    "Commerce": [(75, 11), (60, 12), (70, 11), (66, 12), (80, 10)],
    "Humanities": [(58, 12), (59, 12), (80, 10), (81, 10), (61, 12)],
}

# Overlapping / ambiguous student profiles (~18% of each stream)
# Represents multi-interest or borderline students so classes are not artificially separable.
OVERLAP_PROFILES = {
    "Science": [(72, 11), (73, 11), (71, 11), (68, 11), (69, 11)],
    "Commerce": [(71, 11), (68, 11), (71, 11), (69, 11), (73, 11)],
    "Humanities": [(67, 11), (66, 11), (73, 11), (73, 11), (68, 11)],
}


def _sample_record(rng: np.random.Generator, profile: list[tuple[float, float]]) -> dict:
    """Sample a single student's integer marks in [0, 100] from normal distributions."""
    record = {}
    for col, (mean, std) in zip(FEATURE_COLUMNS, profile):
        raw_mark = rng.normal(loc=mean, scale=std)
        record[col] = int(np.clip(np.round(raw_mark), 0, 100))
    return record


def generate_synthetic_dataset(
    n_records: int = TOTAL_RECORDS,
    random_state: int = RANDOM_STATE,
    overlap_fraction: float = 0.18,
) -> pd.DataFrame:
    """
    Generate a reproducible synthetic dataset of student marks and streams.

    Parameters
    ----------
    n_records : int
        Exact number of student records to generate (default: 600).
    random_state : int
        Seed for reproducible random generation.
    overlap_fraction : float
        Proportion of records per stream drawn from overlapping profiles.

    Returns
    -------
    pd.DataFrame
        Validated DataFrame with 5 integer mark columns and Recommended_Stream.
    """
    rng = np.random.default_rng(random_state)
    per_class = n_records // len(STREAM_CLASSES)
    remainder = n_records % len(STREAM_CLASSES)

    records = []
    seen_rows = set()

    for idx, stream in enumerate(STREAM_CLASSES):
        target_count = per_class + (1 if idx < remainder else 0)
        n_overlap = int(round(target_count * overlap_fraction))
        n_typical = target_count - n_overlap

        # Generate typical and overlapping records while preventing duplicates
        profile_plan = [TYPICAL_PROFILES[stream]] * n_typical + [
            OVERLAP_PROFILES[stream]
        ] * n_overlap

        for profile in profile_plan:
            while True:
                rec = _sample_record(rng, profile)
                rec[TARGET_COLUMN] = stream
                row_key = tuple(rec[col] for col in FEATURE_COLUMNS) + (stream,)
                if row_key not in seen_rows:
                    seen_rows.add(row_key)
                    records.append(rec)
                    break

    df = pd.DataFrame(records)
    # Shuffle deterministically
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return df


def validate_dataset(df: pd.DataFrame, expected_rows: int = TOTAL_RECORDS) -> None:
    """Validate dataset shape, columns, value ranges, nulls, duplicates, and classes."""
    expected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    if list(df.columns) != expected_columns:
        raise ValueError(
            f"Column mismatch. Expected {expected_columns}, got {list(df.columns)}"
        )
    if len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} records, got {len(df)}")
    if df.isnull().any().any():
        raise ValueError("Dataset contains missing values.")
    if df.duplicated().any():
        raise ValueError("Dataset contains duplicate records.")

    for col in FEATURE_COLUMNS:
        if not pd.api.types.is_integer_dtype(df[col]):
            raise ValueError(f"Column {col} must have integer dtype.")
        if (df[col] < 0).any() or (df[col] > 100).any():
            raise ValueError(f"Column {col} contains marks outside [0, 100].")

    present_classes = set(df[TARGET_COLUMN].unique())
    if present_classes != set(STREAM_CLASSES):
        raise ValueError(
            f"Target classes mismatch. Expected {set(STREAM_CLASSES)}, got {present_classes}"
        )


def save_dataset(output_path: Path = DATA_PATH) -> pd.DataFrame:
    """Generate, validate, and save the synthetic dataset to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_dataset()
    validate_dataset(df)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    dataset = save_dataset()
    print(f"Dataset generated and validated successfully: {DATA_PATH}")
    print(f"Total records: {len(dataset)}")
    print("Class distribution:")
    print(dataset[TARGET_COLUMN].value_counts().to_string())
