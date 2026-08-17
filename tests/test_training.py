from pathlib import Path

import pandas as pd

from src.train import FEATURES, build_clusterer, load_data, split_data, train_project


ROOT = Path(__file__).resolve().parents[1]


def test_dataset_and_split_are_reproducible() -> None:
    frame = load_data(ROOT / "data/raw/housing.csv")
    first_train, first_test = split_data(frame)
    second_train, second_test = split_data(frame)
    assert first_train.index.equals(second_train.index)
    assert first_test.index.equals(second_test.index)
    assert set(first_train.index).isdisjoint(first_test.index)


def test_clusterer_produces_six_clusters() -> None:
    frame = pd.DataFrame({
        "Latitude": [32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43],
        "Longitude": [-124, -123, -122, -121, -120, -119, -118, -117, -116, -115, -114, -113],
        "MedInc": [1, 1.2, 2, 2.2, 3, 3.2, 4, 4.2, 5, 5.2, 6, 6.2],
    })
    labels = build_clusterer().fit_predict(frame[FEATURES])
    assert len(set(labels)) == 6


def test_training_writes_models_metrics_and_plot(tmp_path: Path) -> None:
    (tmp_path / "data/raw").mkdir(parents=True)
    source = pd.read_csv(ROOT / "data/raw/housing.csv").head(1200)
    source.to_csv(tmp_path / "data/raw/housing.csv", index=False)
    metrics = train_project(tmp_path)
    assert metrics["clusters"] == 6
    assert metrics["classifier_accuracy"] >= 0.9
    assert (tmp_path / "models/kmeans_pipeline.joblib").is_file()
    assert (tmp_path / "models/cluster_classifier.joblib").is_file()
    assert (tmp_path / "data/eval/clusters.png").stat().st_size > 0
