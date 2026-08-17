"""Train six California housing clusters and a supervised cluster predictor."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURES = ["Latitude", "Longitude", "MedInc"]
RANDOM_STATE = 42


def load_data(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = set(FEATURES).difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    clean = frame[FEATURES].dropna().copy()
    if clean.empty:
        raise ValueError("Dataset has no usable housing rows.")
    return clean


def split_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return train_test_split(frame, test_size=0.2, random_state=RANDOM_STATE)


def build_clusterer() -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("kmeans", KMeans(n_clusters=6, n_init=20, random_state=RANDOM_STATE)),
    ])


def build_classifier() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=250,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def plot_clusters(train: pd.DataFrame, test: pd.DataFrame, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(10, 8))
    train_plot = axis.scatter(
        train["Longitude"], train["Latitude"], c=train["cluster"],
        cmap="tab10", s=8, alpha=0.45, label="Train",
    )
    axis.scatter(
        test["Longitude"], test["Latitude"], c=test["cluster"],
        cmap="tab10", marker="x", s=18, alpha=0.65, label="Test prediction",
    )
    axis.set(title="California housing clusters (location + median income)", xlabel="Longitude", ylabel="Latitude")
    axis.legend(loc="lower left")
    figure.colorbar(train_plot, ax=axis, label="Cluster")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def train_project(root: Path) -> dict[str, object]:
    data = load_data(root / "data/raw/housing.csv")
    train, test = split_data(data)

    clusterer = build_clusterer()
    train_clusters = clusterer.fit_predict(train[FEATURES])
    test_clusters = clusterer.predict(test[FEATURES])

    train_labeled = train.assign(cluster=train_clusters)
    test_labeled = test.assign(cluster=test_clusters)

    classifier = build_classifier()
    classifier.fit(train[FEATURES], train_clusters)
    supervised_predictions = classifier.predict(test[FEATURES])

    scaled_train = clusterer.named_steps["scale"].transform(train[FEATURES])
    metrics: dict[str, object] = {
        "rows": int(len(data)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "clusters": 6,
        "silhouette_train": float(silhouette_score(scaled_train, train_clusters, sample_size=5000, random_state=RANDOM_STATE)),
        "classifier_accuracy": float(accuracy_score(test_clusters, supervised_predictions)),
        "classifier_macro_f1": float(f1_score(test_clusters, supervised_predictions, average="macro")),
        "classification_report": classification_report(test_clusters, supervised_predictions, output_dict=True),
    }

    eval_dir = root / "data/eval"
    models_dir = root / "models"
    eval_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    train_labeled.to_csv(eval_dir / "housing_train_clusters.csv", index=False)
    test_labeled.assign(supervised_prediction=supervised_predictions).to_csv(
        eval_dir / "housing_test_clusters.csv", index=False
    )
    (eval_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_clusters(train_labeled, test_labeled, eval_dir / "clusters.png")
    joblib.dump(clusterer, models_dir / "kmeans_pipeline.joblib")
    joblib.dump(classifier, models_dir / "cluster_classifier.joblib")
    return metrics


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    print(json.dumps(train_project(project_root), indent=2))
