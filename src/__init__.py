"""
Case Study No. 114: Course Stream Recommender with MLP Classifier.

Shared constants and project paths used across dataset generation,
model training, evaluation, notebook execution, and Streamlit UI.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "student_marks.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "stream_model.pkl"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.pkl"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"

FEATURE_COLUMNS = [
    "Mathematics",
    "Science",
    "English",
    "Social_Studies",
    "Accountancy_Basics",
]

FEATURE_DISPLAY_NAMES = {
    "Mathematics": "Mathematics",
    "Science": "Science",
    "English": "English",
    "Social_Studies": "Social Studies",
    "Accountancy_Basics": "Accountancy Basics",
}

TARGET_COLUMN = "Recommended_Stream"
STREAM_CLASSES = ["Science", "Commerce", "Humanities"]
RANDOM_STATE = 42
CLOSE_PROB_THRESHOLD = 0.10  # 10 percentage points (configurable project heuristic)
