import pytest
from app import app


@pytest.fixture
def client():
    """Creates a lightweight test client for the Flask app."""
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_health_endpoint(client):
    """Verify /health returns HTTP 200 and status ok."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "ok"
    assert "model_repo" in data


def test_home_page_loads(client):
    """Verify the browser UI (GET /) loads cleanly."""
    response = client.get("/")
    assert response.status_code == 200
    assert b"Iris Species Predictor" in response.data


def test_predict_valid_input(client):
    """Verify POST /predict returns a valid prediction for known Setosa features."""
    response = client.post(
        "/predict",
        json={"features": [5.1, 3.5, 1.4, 0.2]},
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data["prediction_label"] == "Setosa"
    assert data["prediction_index"] == 0


def test_predict_invalid_input(client):
    """Verify POST /predict rejects incomplete inputs with HTTP 400."""
    response = client.post(
        "/predict",
        json={"features": [5.1, 3.5]},  # Only 2 features instead of 4
    )
    assert response.status_code == 400
    data = response.get_json()
    assert "error" in data
