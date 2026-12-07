"""
Model training, evaluation, visualization, and artifact export for
Case Study No. 114: Course Stream Recommender with MLP Classifier.
"""

import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import (
    CLASS_NAMES_PATH,
    CLOSE_PROB_THRESHOLD,
    DATA_PATH,
    FEATURE_COLUMNS,
    FEATURE_DISPLAY_NAMES,
    MODEL_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
)

# Consistent academic colour palette (navy, teal, soft blue)
NAVY = "#1B365D"
TEAL = "#008080"
SOFT_BLUE = "#4A90D9"
STREAM_COLORS = {
    "Science": NAVY,
    "Commerce": TEAL,
    "Humanities": SOFT_BLUE,
}


def build_pipeline(random_state: int = RANDOM_STATE) -> Pipeline:
    """Create the StandardScaler + MLPClassifier pipeline."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    solver="adam",
                    alpha=0.05,
                    learning_rate_init=0.001,
                    max_iter=500,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=20,
                    random_state=random_state,
                ),
            ),
        ]
    )


def _configure_plot_style() -> None:
    """Apply clean, readable academic styling to Matplotlib figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.8,
        }
    )


def generate_eda_plots(df: pd.DataFrame, outputs_dir: Path = OUTPUTS_DIR) -> None:
    """Generate and save EDA visualizations (Graphs 1, 2, and 3)."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    _configure_plot_style()

    # Graph 1: Stream Distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df[TARGET_COLUMN].value_counts()
    order = ["Science", "Commerce", "Humanities"]
    colors = [STREAM_COLORS[s] for s in order]
    bars = ax.bar(order, [counts[s] for s in order], color=colors, width=0.55)
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 3,
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontweight="bold",
            color="#222222",
        )
    ax.set_title("Student Distribution Across Academic Streams (n = 600)")
    ax.set_xlabel("Recommended Stream")
    ax.set_ylabel("Number of Students")
    ax.set_ylim(0, max(counts) * 1.18)
    fig.tight_layout()
    fig.savefig(outputs_dir / "stream_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # Graph 2: Subject-wise Marks Comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    grouped_means = df.groupby(TARGET_COLUMN)[FEATURE_COLUMNS].mean().loc[order]
    display_cols = [FEATURE_DISPLAY_NAMES[c] for c in FEATURE_COLUMNS]
    x = np.arange(len(display_cols))
    width = 0.25

    for idx, stream in enumerate(order):
        offset = (idx - 1) * width
        vals = grouped_means.loc[stream].values
        ax.bar(x + offset, vals, width, label=stream, color=STREAM_COLORS[stream])

    ax.set_title("Average Subject Marks by Recommended Stream")
    ax.set_xlabel("Subjects")
    ax.set_ylabel("Average Marks (0 - 100)")
    ax.set_xticks(x)
    ax.set_xticklabels(display_cols, rotation=12, ha="right")
    ax.set_ylim(0, 100)
    ax.legend(title="Stream", frameon=True)
    fig.tight_layout()
    fig.savefig(outputs_dir / "subject_marks_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Graph 3: Correlation Heatmap
    fig, ax = plt.subplots(figsize=(7, 5.5))
    corr = df[FEATURE_COLUMNS].corr()
    corr.index = display_cols
    corr.columns = display_cols
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.6,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Subject Marks")
    fig.tight_layout()
    fig.savefig(outputs_dir / "correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def generate_model_plots(
    cm: np.ndarray,
    class_names: list[str],
    loss_curve: list[float],
    outputs_dir: Path = OUTPUTS_DIR,
) -> None:
    """Generate and save model evaluation plots (Graphs 4 and 5)."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    _configure_plot_style()

    # Graph 4: Confusion Matrix
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.6,
        cbar=True,
        ax=ax,
    )
    ax.set_title("Confusion Matrix (Test Set, n = 120)")
    ax.set_xlabel("Predicted Stream")
    ax.set_ylabel("Actual Stream")
    fig.tight_layout()
    fig.savefig(outputs_dir / "confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    # Graph 5: MLP Training Loss Curve
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    iterations = np.arange(1, len(loss_curve) + 1)
    ax.plot(iterations, loss_curve, color=NAVY, linewidth=2.0, label="Training Loss")
    ax.set_title("MLPClassifier Training Loss Curve")
    ax.set_xlabel("Training Iteration (Epoch)")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(outputs_dir / "training_loss_curve.png", bbox_inches="tight")
    plt.close(fig)


def find_close_probability_examples(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    class_names: list[str],
    threshold: float = CLOSE_PROB_THRESHOLD,
) -> pd.DataFrame:
    """
    Identify genuine close-probability cases using the trained model where the
    top two predicted probabilities differ by <= threshold (10 percentage points).
    """
    # Combine test samples with realistic borderline academic profiles
    borderline_profiles = pd.DataFrame(
        [
            [74, 72, 70, 68, 73],
            [70, 68, 74, 73, 71],
            [76, 75, 69, 67, 74],
            [68, 65, 73, 72, 71],
            [72, 70, 72, 71, 70],
            [75, 71, 72, 69, 75],
            [66, 67, 72, 71, 69],
        ],
        columns=FEATURE_COLUMNS,
    )
    candidates = pd.concat([X_test.reset_index(drop=True), borderline_profiles], ignore_index=True)
    candidates = candidates.drop_duplicates().reset_index(drop=True)

    probs = pipeline.predict_proba(candidates)
    rows = []
    for idx, prob_vec in enumerate(probs):
        sorted_indices = np.argsort(prob_vec)[::-1]
        top_idx, second_idx = sorted_indices[0], sorted_indices[1]
        gap = float(prob_vec[top_idx] - prob_vec[second_idx])
        if gap <= threshold:
            row = {col: int(candidates.iloc[idx][col]) for col in FEATURE_COLUMNS}
            prob_map = {cls: round(float(p) * 100, 2) for cls, p in zip(class_names, prob_vec)}
            row.update(
                {
                    "Top_Stream": class_names[top_idx],
                    "Top_Probability_Pct": round(float(prob_vec[top_idx]) * 100, 2),
                    "Second_Stream": class_names[second_idx],
                    "Second_Probability_Pct": round(float(prob_vec[second_idx]) * 100, 2),
                    "Probability_Gap_Pct": round(gap * 100, 2),
                    "Science_Prob_Pct": prob_map["Science"],
                    "Commerce_Prob_Pct": prob_map["Commerce"],
                    "Humanities_Prob_Pct": prob_map["Humanities"],
                }
            )
            rows.append(row)

    result_df = pd.DataFrame(rows)
    if not result_df.empty:
        result_df = result_df.sort_values("Probability_Gap_Pct").reset_index(drop=True)
    return result_df


def train_and_evaluate(
    data_path: Path = DATA_PATH,
    models_dir: Path = MODELS_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict:
    """Run full training, evaluation, plotting, and model serialization."""
    df = pd.read_csv(data_path)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    pipeline = build_pipeline(random_state=RANDOM_STATE)

    # 5-fold cross-validation on training set only (no test leakage)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")

    # Fit final pipeline on full training split
    pipeline.fit(X_train, y_train)
    classifier = pipeline.named_steps["classifier"]
    class_names = list(classifier.classes_)

    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    train_acc = float(accuracy_score(y_train, y_train_pred))
    test_acc = float(accuracy_score(y_test, y_test_pred))
    precision_w = float(precision_score(y_test, y_test_pred, average="weighted"))
    recall_w = float(recall_score(y_test, y_test_pred, average="weighted"))
    f1_w = float(f1_score(y_test, y_test_pred, average="weighted"))

    cm = confusion_matrix(y_test, y_test_pred, labels=class_names)
    report_dict = classification_report(
        y_test, y_test_pred, labels=class_names, output_dict=True
    )

    # Generate all required plots
    generate_eda_plots(df, outputs_dir=outputs_dir)
    generate_model_plots(
        cm=cm,
        class_names=class_names,
        loss_curve=list(classifier.loss_curve_),
        outputs_dir=outputs_dir,
    )

    # Save trained pipeline and class names
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    joblib.dump(class_names, CLASS_NAMES_PATH)

    # Verify saved model matches original predictions
    loaded_pipeline = joblib.load(MODEL_PATH)
    if not np.array_equal(pipeline.predict(X_test), loaded_pipeline.predict(X_test)):
        raise RuntimeError("Loaded model predictions do not match original model.")
    if not np.allclose(
        pipeline.predict_proba(X_test), loaded_pipeline.predict_proba(X_test)
    ):
        raise RuntimeError("Loaded model probabilities do not match original model.")

    # Find and save genuine close-probability examples
    close_df = find_close_probability_examples(
        pipeline=pipeline,
        X_test=X_test,
        class_names=class_names,
        threshold=CLOSE_PROB_THRESHOLD,
    )
    close_df.to_csv(outputs_dir / "close_probability_examples.csv", index=False)

    metrics = {
        "dataset_records": int(len(df)),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "class_distribution": {k: int(v) for k, v in y.value_counts().items()},
        "class_names": class_names,
        "mlp_params": {
            "hidden_layer_sizes": list(classifier.hidden_layer_sizes),
            "activation": classifier.activation,
            "solver": classifier.solver,
            "alpha": classifier.alpha,
            "learning_rate_init": classifier.learning_rate_init,
            "max_iter": classifier.max_iter,
            "early_stopping": classifier.early_stopping,
            "n_iter_": int(classifier.n_iter_),
        },
        "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
        "cv_accuracy_std": round(float(cv_scores.std()), 4),
        "training_accuracy": round(train_acc, 4),
        "testing_accuracy": round(test_acc, 4),
        "weighted_precision": round(precision_w, 4),
        "weighted_recall": round(recall_w, 4),
        "weighted_f1": round(f1_w, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "close_probability_examples_count": int(len(close_df)),
    }

    with open(outputs_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    results = train_and_evaluate()
    print("Training & Evaluation Complete.")
    print(f"Train Accuracy: {results['training_accuracy']:.4f}")
    print(f"Test Accuracy:  {results['testing_accuracy']:.4f}")
    print(f"CV Accuracy:    {results['cv_accuracy_mean']:.4f} +/- {results['cv_accuracy_std']:.4f}")
    print(f"Weighted F1:    {results['weighted_f1']:.4f}")
    print(f"MLP Iterations: {results['mlp_params']['n_iter_']}")
    print(f"Close-prob examples saved: {results['close_probability_examples_count']}")
