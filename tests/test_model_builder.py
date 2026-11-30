"""Model Builder: learning types, typed parameters, algorithm advisor, auto-tuning and unsupervised models."""

import numpy as np
import pandas as pd
import pytest

from orrery.sdk import OrreryError

S: dict = {}


@pytest.fixture(scope="module")
def project(client):
    return client.create_project("model-builder", "learning types & advisor")["id"]


@pytest.fixture(scope="module")
def customers(client, project, tmp_path_factory):
    """Three well-separated customer segments plus a few injected anomalies."""
    rng = np.random.default_rng(7)
    centers = np.array([[25, 20_000, 2], [45, 60_000, 12], [65, 35_000, 30]], dtype=float)
    rows = []
    for i, c in enumerate(centers):
        for _ in range(150):
            rows.append([*(c + rng.normal(0, [3, 2500, 1.5])), "normal", f"seg{i}"])
    for _ in range(9):
        rows.append([rng.uniform(18, 90), rng.uniform(150_000, 300_000), rng.uniform(80, 120), "fraud", "x"])
    df = pd.DataFrame(rows, columns=["age", "spend", "visits", "label", "segment"])
    df["age"], df["visits"] = df["age"].round(1), df["visits"].round(1)
    p = tmp_path_factory.mktemp("mb") / "customers.csv"
    df.sample(frac=1, random_state=1).to_csv(p, index=False)
    return client.upload_dataset(project, "customers", p)


def test_task_catalog_groups_learning_types(client):
    cat = client._json("GET", "/api/v1/training-tasks")
    assert set(cat["learning_types"]) == {"supervised", "unsupervised", "generative"}
    tasks = {t["name"]: t for t in cat["tasks"]}
    assert tasks["clustering"]["learning"] == "unsupervised" and "kmeans" in tasks["clustering"]["templates"]
    assert tasks["classification"]["learning"] == "supervised"
    assert tasks["text_generation"]["templates"] == ["llm_finetune"]
    templates = {t["name"]: t for t in client._json("GET", "/api/v1/training-templates")}
    lr = {p["name"]: p for p in templates["logistic_regression"]["params"]}
    assert lr["C"]["type"] == "float" and lr["C"]["min"] > 0 and lr["C"]["description"]
    assert templates["kmeans"]["learning"] == "unsupervised" and templates["kmeans"]["when_to_use"]


def test_advisor_infers_problem_and_ranks_algorithms(client, customers):
    rec = client.recommend(customers["id"])
    assert rec["task_type"] == "clustering" and rec["learning"] == "unsupervised"
    assert rec["recommendations"][0]["template"] == "kmeans" and rec["recommendations"][0]["reasons"]
    rec = client.recommend(customers["id"], target="label")
    assert rec["task_type"] == "classification"
    top = rec["recommendations"][0]
    assert top["params"].get("class_weight") == "balanced"  # 2% minority class
    assert any("imbalanced" in r for r in rec["reasons"]) and rec["primary_metric"] == "f1"
    rec = client.recommend(customers["id"], target="label", task_type="anomaly_detection")
    assert rec["recommendations"][0]["template"] == "isolation_forest"
    assert 0.01 < rec["recommendations"][0]["params"]["contamination"] < 0.05
    rec = client.recommend(customers["id"], target="spend")
    assert rec["task_type"] == "regression"
    with pytest.raises(OrreryError) as e:
        client.recommend(customers["id"], task_type="classification")
    assert e.value.status == 400 and "target" in str(e.value)


def test_parameters_are_validated_against_the_schema(client, project, customers):
    with pytest.raises(OrreryError) as e:
        client.train(project, customers["id"], "random_forest", target="label", params={"n_estimators": 0},
                     allow_warnings=True, override_reason="t")
    assert e.value.status in (400, 409, 422) and "minimum" in str(e.value)
    with pytest.raises(OrreryError) as e:
        client.train(project, customers["id"], "random_forest", target="label", params={"max_features": "all"},
                     allow_warnings=True, override_reason="t")
    assert "one of" in str(e.value)
    with pytest.raises(OrreryError) as e:  # supervised needs a target
        client.train(project, customers["id"], "random_forest", task_type="classification",
                     allow_warnings=True, override_reason="t")
    assert "supervised" in str(e.value)


def test_kmeans_auto_tunes_k_and_serves_segments(client, project, customers):
    run = client.train(project, customers["id"], "kmeans", task_type="clustering",
                       exclude_columns=["label", "segment"], tuning={"enabled": True, "trials": 6},
                       register_as="segments", allow_warnings=True, override_reason="t")
    done = client.wait_run(run["id"], timeout=300)
    logs = client._json("GET", f"/api/v1/training-runs/{run['id']}/logs")["text"]
    assert done["status"] == "succeeded", logs
    assert done["metrics"]["test_silhouette"] > 0.4
    assert done["metrics"]["test_n_clusters"] in (3, 4)  # three segments (+ the far-away anomalies)
    S["segments_version"] = done["model_version_id"]
    dep = client.deploy(project, "segments", done["model_version_id"], skip_quality_gates=True, reason="test")
    client.wait_deployment(dep["id"])
    out = client.predict("segments", [{"age": 25, "spend": 20_000, "visits": 2}, {"age": 65, "spend": 35_000, "visits": 30}])
    assert {"cluster", "prediction"} <= set(out.outputs[0])
    assert out.outputs[0]["cluster"] != out.outputs[1]["cluster"]


def test_isolation_forest_flags_anomalies_and_uses_labels_only_for_evaluation(client, project, customers):
    run = client.train(project, customers["id"], "isolation_forest", task_type="anomaly_detection", target="label",
                       exclude_columns=["segment"], params={"contamination": 0.02}, register_as="fraud-screen",
                       allow_warnings=True, override_reason="t")
    done = client.wait_run(run["id"], timeout=300)
    assert done["status"] == "succeeded", client._json("GET", f"/api/v1/training-runs/{run['id']}/logs")["text"]
    m = done["metrics"]
    assert m["test_recall"] >= 0.5 and "test_anomaly_rate" in m
    dep = client.deploy(project, "fraud-screen", done["model_version_id"], skip_quality_gates=True, reason="test")
    client.wait_deployment(dep["id"])
    out = client.predict("fraud-screen", [{"age": 40, "spend": 250_000, "visits": 100}, {"age": 45, "spend": 60_000, "visits": 12}])
    assert out.outputs[0]["is_anomaly"] is True and out.outputs[1]["is_anomaly"] is False
    assert out.outputs[0]["anomaly_score"] > out.outputs[1]["anomaly_score"]


def test_random_search_tunes_a_supervised_model(client, project, customers):
    run = client.train(project, customers["id"], "random_forest", task_type="classification", target="segment",
                       exclude_columns=["label"], tuning={"enabled": True, "method": "random", "trials": 4, "cv": 3},
                       allow_warnings=True, override_reason="t")
    done = client.wait_run(run["id"], timeout=300)
    assert done["status"] == "succeeded", client._json("GET", f"/api/v1/training-runs/{run['id']}/logs")["text"]
    assert done["metrics"]["test_accuracy"] > 0.9
    tuning = done["config"]["tuning"]
    assert tuning["enabled"] and tuning["trials"] == 4


def test_pca_reduces_dimensions(client, project, customers):
    run = client.train(project, customers["id"], "pca", task_type="dimensionality_reduction",
                       exclude_columns=["label", "segment"], params={"n_components": 2},
                       allow_warnings=True, override_reason="t")
    done = client.wait_run(run["id"], timeout=300)
    assert done["status"] == "succeeded", client._json("GET", f"/api/v1/training-runs/{run['id']}/logs")["text"]
    assert done["metrics"]["test_explained_variance"] > 0.6
