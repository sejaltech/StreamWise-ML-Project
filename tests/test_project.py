"""
Automated QA test suite for Case Study No. 114:
Course Stream Recommender with MLP Classifier.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from streamlit.testing.v1 import AppTest

from src import (
    CLASS_NAMES_PATH,
    DATA_PATH,
    FEATURE_COLUMNS,
    MODEL_PATH,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    STREAM_CLASSES,
    TARGET_COLUMN,
)
from src.generate_dataset import validate_dataset
from src.prediction import load_model_artifacts, predict_stream


def test_dataset_valid():
    """Verify synthetic dataset has 600 valid records and passes all quality checks."""
    assert DATA_PATH.exists(), "Dataset CSV is missing."
    df = pd.read_csv(DATA_PATH)
    validate_dataset(df, expected_rows=600)
    assert set(df[TARGET_COLUMN].unique()) == set(STREAM_CLASSES)


def test_model_artifacts_and_pipeline():
    """Verify saved pipeline contains StandardScaler + MLPClassifier and valid classes."""
    pipeline, class_names = load_model_artifacts(MODEL_PATH, CLASS_NAMES_PATH)
    assert isinstance(pipeline, Pipeline)
    assert isinstance(pipeline.named_steps["scaler"], StandardScaler)
    assert isinstance(pipeline.named_steps["classifier"], MLPClassifier)
    assert class_names == list(pipeline.named_steps["classifier"].classes_)
    assert set(class_names) == set(STREAM_CLASSES)


def test_missing_model_file_raises():
    """Verify missing model file raises a clear FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_model_artifacts(Path("/nonexistent/stream_model.pkl"), CLASS_NAMES_PATH)


@pytest.mark.parametrize(
    "marks, expected_stream",
    [
        (
            {
                "Mathematics": 92,
                "Science": 94,
                "English": 72,
                "Social_Studies": 64,
                "Accountancy_Basics": 58,
            },
            "Science",
        ),
        (
            {
                "Mathematics": 84,
                "Science": 58,
                "English": 74,
                "Social_Studies": 68,
                "Accountancy_Basics": 93,
            },
            "Commerce",
        ),
        (
            {
                "Mathematics": 56,
                "Science": 55,
                "English": 92,
                "Social_Studies": 94,
                "Accountancy_Basics": 60,
            },
            "Humanities",
        ),
    ],
)
def test_strong_stream_profiles(marks, expected_stream):
    """Verify strong domain-oriented profiles predict the expected stream."""
    result = predict_stream(marks)
    assert result["recommended_stream"] == expected_stream
    assert result["top_stream"] == expected_stream
    total_prob = sum(result["probabilities"].values())
    assert np.isclose(total_prob, 1.0, atol=1e-5)
    assert np.isclose(sum(result["probabilities_pct"].values()), 100.0, atol=0.1)


def test_balanced_and_extreme_inputs():
    """Verify balanced, all-zero, and all-100 inputs behave safely with warnings."""
    balanced = {col: 70 for col in FEATURE_COLUMNS}
    res_bal = predict_stream(balanced)
    assert res_bal["extreme_input_warning"] is not None
    assert np.isclose(sum(res_bal["probabilities"].values()), 1.0, atol=1e-5)

    zeros = {col: 0 for col in FEATURE_COLUMNS}
    res_zero = predict_stream(zeros)
    assert res_zero["extreme_input_warning"] is not None
    assert np.isclose(sum(res_zero["probabilities"].values()), 1.0, atol=1e-5)

    hundreds = {col: 100 for col in FEATURE_COLUMNS}
    res_max = predict_stream(hundreds)
    assert res_max["extreme_input_warning"] is not None
    assert np.isclose(sum(res_max["probabilities"].values()), 1.0, atol=1e-5)


def test_repeated_predictions_deterministic():
    """Verify repeated predictions on identical marks return identical results."""
    marks = {
        "Mathematics": 78,
        "Science": 80,
        "English": 72,
        "Social_Studies": 65,
        "Accountancy_Basics": 62,
    }
    res1 = predict_stream(marks)
    res2 = predict_stream(marks)
    assert res1["recommended_stream"] == res2["recommended_stream"]
    assert res1["probabilities"] == res2["probabilities"]


def test_close_probability_examples_genuine():
    """Verify saved close-probability examples trigger close-probability warning."""
    csv_path = OUTPUTS_DIR / "close_probability_examples.csv"
    assert csv_path.exists()
    close_df = pd.read_csv(csv_path)
    assert len(close_df) >= 3

    for _, row in close_df.head(3).iterrows():
        marks = {col: int(row[col]) for col in FEATURE_COLUMNS}
        res = predict_stream(marks)
        assert res["is_close_probability"] is True
        assert res["close_probability_warning"] is not None
        assert res["probability_gap_pct"] <= 10.0


def test_required_outputs_and_reports_exist():
    """Verify all required graphs, metrics, notebook, and PDF report exist."""
    required_files = [
        OUTPUTS_DIR / "stream_distribution.png",
        OUTPUTS_DIR / "subject_marks_comparison.png",
        OUTPUTS_DIR / "correlation_heatmap.png",
        OUTPUTS_DIR / "confusion_matrix.png",
        OUTPUTS_DIR / "training_loss_curve.png",
        OUTPUTS_DIR / "evaluation_metrics.json",
        OUTPUTS_DIR / "close_probability_examples.csv",
        REPORTS_DIR / "Counsellor_Report.pdf",
        PROJECT_ROOT / "notebooks" / "stream_recommender.ipynb",
    ]
    for path in required_files:
        assert path.exists(), f"Missing required deliverable: {path}"
        assert path.stat().st_size > 0, f"Empty deliverable: {path}"

    with open(OUTPUTS_DIR / "evaluation_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    assert metrics["dataset_records"] == 600
    assert metrics["train_records"] == 480
    assert metrics["test_records"] == 120


def test_streamlit_app_end_to_end():
    """Test Streamlit UI navigation, sliders, prediction, and reset functionality."""
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    # Click Hero CTA button on Home to navigate to Stream Recommender
    cta_btn = next(b for b in at.button if b.label == "Find Your Stream")
    cta_btn.click().run()
    assert not at.exception
    assert len(at.slider) == 5

    # Set Science-oriented marks and click Generate Recommendation
    at.slider[0].set_value(90)  # Mathematics
    at.slider[1].set_value(92)  # Science
    at.slider[2].set_value(70)  # English
    at.slider[3].set_value(62)  # Social Studies
    at.slider[4].set_value(58)  # Accountancy Basics
    gen_btn = next(b for b in at.button if b.label == "Generate Recommendation")
    gen_btn.click().run()
    assert not at.exception
    assert any("Science" in s.value for s in at.success)

    # Test Reset button
    reset_btn = next(b for b in at.button if b.label == "Reset")
    reset_btn.click().run()
    assert not at.exception
    assert all(sl.value == 70 for sl in at.slider)

    # Verify Model Analytics and About pages render cleanly
    for fn_name in ("page_analytics", "page_about"):
        page_at = AppTest.from_string(
            f"import app; app.{fn_name}()", default_timeout=15
        )
        page_at.run()
        assert not page_at.exception
