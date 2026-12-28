"""API validation and end-to-end consistency with the exported model."""
import json

import joblib
import numpy as np
import pytest

from src.data.load_data import FEATURE_NAMES
from src.data.preprocessing import scale
from src.models.model_utils import load_ann, predict_malignant_probability
from src.utils.paths import MODELS, PREPROCESSING

pytestmark = pytest.mark.artifacts


def post(client, features, path="/predict"):
    # json.dumps emits NaN / Infinity, which httpx's own encoder would refuse to send.
    return client.post(path, content=json.dumps({"features": features}),
                       headers={"Content-Type": "application/json"})


@pytest.mark.parametrize("name", ["reference_ann", "optimized_ann", "regularized_ann",
                                  "combined_ann", "best_model"])
def test_saved_models_load_and_output_probabilities(name, splits):
    model = load_ann(MODELS / f"{name}.keras")
    output = np.asarray(model(splits.X_test_scaled))
    assert output.shape == (85, 2)
    np.testing.assert_allclose(output.sum(axis=1), 1, atol=1e-5)


def test_missing_model_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="training pipeline"):
        load_ann(tmp_path / "absent.keras")


def test_saved_scaler_is_the_training_scaler(splits):
    saved = joblib.load(PREPROCESSING / "scaler.pkl")
    np.testing.assert_allclose(saved.mean_, splits.scaler.mean_)
    assert list(saved.feature_names_in_) == FEATURE_NAMES


def test_root_and_health(client, metadata):
    assert client.get("/").json()["documentation"] == "/docs"
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] and health.json()["preprocessing_loaded"]
    assert health.json()["model_name"] == metadata["model_name"]


def test_every_test_sample_matches_direct_inference(client, splits, metadata):
    """End to end: raw values through HTTP == saved scaler + saved model."""
    scaler = joblib.load(PREPROCESSING / "scaler.pkl")
    expected = predict_malignant_probability(load_ann(MODELS / "best_model.keras"),
                                             scale(scaler, splits.X_test))
    for row, proba in zip(splits.X_test.to_dict("records"), expected):
        body = post(client, row).json()
        assert body["probabilities"]["Malignant"] == pytest.approx(proba, abs=1e-6)
        assert sum(body["probabilities"].values()) == pytest.approx(1)
        assert body["predicted_class"] == ("Malignant" if proba >= metadata["decision_threshold"]
                                           else "Benign")


def test_key_order_does_not_matter_and_list_is_accepted(client, sample):
    expected = post(client, sample).json()
    assert post(client, dict(reversed(sample.items()))).json() == expected
    assert post(client, [sample[f] for f in FEATURE_NAMES]).json() == expected


@pytest.mark.parametrize("path", ["/predict", "/explain"])
@pytest.mark.parametrize("change, message", [
    (lambda s: s.pop("radius_mean"), "missing features: radius_mean"),
    (lambda s: s.update(radius=1.0), "unknown features: radius"),
    (lambda s: s.update(radius_mean=float("nan")), "must be finite"),
    (lambda s: s.update(radius_mean=float("inf")), "must be finite"),
    (lambda s: s.update(radius_mean="large"), "must be a number"),
    (lambda s: s.update(radius_mean="14.2"), "must be a number"),
    (lambda s: s.update(radius_mean=None), "must be a number"),
    (lambda s: s.update(radius_mean=True), "must be a number"),
    (lambda s: s.update(radius_mean=-3), "cannot be negative"),
])
def test_invalid_features_are_rejected(client, sample, path, change, message):
    change(sample)
    response = post(client, sample, path)
    assert response.status_code == 422
    assert message in response.json()["detail"][0]["msg"]


@pytest.mark.parametrize("length", [0, 29, 31])
def test_wrong_dimension_is_rejected(client, length):
    response = post(client, [1.0] * length)
    assert response.status_code == 422
    assert f"got {length}" in response.json()["detail"][0]["msg"]


def test_empty_body_is_rejected(client):
    assert client.post("/predict", json={}).status_code == 422


def test_values_outside_the_training_range_are_flagged(client, sample):
    sample["area_worst"] = 99999.0
    assert post(client, sample).json()["out_of_range_features"] == ["area_worst"]


def test_explanation_adds_up_to_the_prediction(client, sample):
    body = post(client, sample, "/explain").json()
    total = body["base_value"] + sum(c["shap_value"] for c in body["contributions"])
    assert total == pytest.approx(body["probabilities"]["Malignant"], abs=1e-5)
    assert body["probabilities"] == post(client, sample).json()["probabilities"]
    assert {c["feature"] for c in body["contributions"]} == set(FEATURE_NAMES)
    sizes = [abs(c["shap_value"]) for c in body["contributions"]]
    assert sizes == sorted(sizes, reverse=True)
    assert post(client, sample, "/explain").json() == body


def test_importance_and_examples(client):
    importance = client.get("/importance").json()
    assert len(importance) == 30
    assert importance[0]["mean_abs_shap"] == max(i["mean_abs_shap"] for i in importance)
    for example in client.get("/examples").json():
        assert post(client, example["features"]).status_code == 200


def test_missing_artifacts_make_the_service_unavailable(tmp_path):
    from app.backend.services.predictor import ArtifactError, PredictorService
    with pytest.raises(ArtifactError, match="Missing artifact"):
        PredictorService(models=tmp_path)
