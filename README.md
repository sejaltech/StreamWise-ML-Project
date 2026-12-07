# Course Stream Recommender with MLP Classifier (Case Study No. 114)

**Module IX:** Neural Networks & Model Deployment Basics | **CO5**

An end-to-end academic Machine Learning project that recommends a suitable school stream (**Science**, **Commerce**, or **Humanities**) from a student's marks in five core subjects using a Scikit-learn `Pipeline` (`StandardScaler` + `MLPClassifier`) deployed in a Streamlit counselling dashboard.

> **Counselling Disclaimer:** This system is built strictly as a **counselling support tool** using a synthetic dataset. It has not been validated on real student outcomes and must **not** be treated as a final academic or career decision.

---

## Problem Statement & Objectives

A school counselling centre wants to suggest a suitable academic stream (**Science**, **Commerce**, or **Humanities**) based on a student's marks (0–100) in:
1. Mathematics
2. Science
3. English
4. Social Studies
5. Accountancy Basics

**Objectives:**
- Generate a reproducible synthetic dataset of 600 student records with realistic subject profiles and overlapping borderline cases.
- Train an `MLPClassifier` inside a leak-free `StandardScaler` + `MLPClassifier` `Pipeline`.
- Evaluate performance using stratified 80:20 train-test split, 5-fold cross-validation, confusion matrix, classification report, and training loss curve.
- Identify genuine close-probability cases (top-two probability gap <= 10 percentage points) and surface clear warnings.
- Deploy an interactive, accessible Streamlit dashboard (`app.py`) and generate a concise `Counsellor_Report.pdf`.

---

## Technology Stack

- **Language:** Python 3.14
- **Data & ML:** NumPy, Pandas, Scikit-learn (`MLPClassifier`, `StandardScaler`, `Pipeline`), Joblib
- **Visualization:** Matplotlib, Seaborn
- **Web UI:** Streamlit
- **Notebook & Testing:** Jupyter Notebook, nbconvert, Pytest
- **Reporting:** fpdf2

---

## Project Structure

```text
ML_Final_Project/
├── data/
│   └── student_marks.csv
├── notebooks/
│   └── stream_recommender.ipynb
├── models/
│   ├── stream_model.pkl
│   └── class_names.pkl
├── src/
│   ├── __init__.py
│   ├── generate_dataset.py
│   ├── train_model.py
│   └── prediction.py
├── outputs/
│   ├── stream_distribution.png
│   ├── subject_marks_comparison.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrix.png
│   ├── training_loss_curve.png
│   ├── evaluation_metrics.json
│   └── close_probability_examples.csv
├── tests/
│   └── test_project.py
├── reports/
│   └── Counsellor_Report.pdf
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Dataset & Model Architecture

- **Dataset (`data/student_marks.csv`):** 600 synthetic records (200 Science, 200 Commerce, 200 Humanities), integer marks in `[0, 100]`, zero missing values, zero duplicates, ~18% overlapping borderline profiles per stream.
- **Train/Test Split:** Stratified 80:20 split (`480` training, `120` testing, `random_state=42`).
- **Pipeline:** `StandardScaler()` -> `MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', solver='adam', alpha=0.05, learning_rate_init=0.001, max_iter=500, early_stopping=True, random_state=42)`.

### Actual Evaluation Results

| Metric | Value |
| :--- | :--- |
| **Training Accuracy** | 83.54% (0.8354) |
| **Testing Accuracy** | 80.83% (0.8083) |
| **5-Fold CV Accuracy (Train)** | 80.63% +/- 4.09% |
| **Weighted Precision** | 0.8135 |
| **Weighted Recall** | 0.8083 |
| **Weighted F1-Score** | 0.8082 |
| **Convergence Iterations** | 59 epochs |

---

## Setup & Usage Commands

### 1. Create Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Synthetic Dataset
```bash
python -m src.generate_dataset
```

### 3. Train Model, Evaluate & Generate Graphs
```bash
python -m src.train_model
```

### 4. Execute Jupyter Notebook
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/stream_recommender.ipynb
```

### 5. Run Automated Tests
```bash
pytest -v
```

### 6. Launch Streamlit Application
```bash
streamlit run app.py
```

---

## Limitations

- Trained on synthetic data; not validated on real longitudinal student outcomes.
- Considers only five academic subject scores and excludes student interests, aptitude tests, and personal career goals.
- The 10-percentage-point close-probability threshold is a configurable project heuristic, not a clinically validated counselling standard.
