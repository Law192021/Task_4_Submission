from fastapi.testclient import TestClient
from app import app
def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "healthy"}
def test_valid_prediction():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"text": "I have a problem with login"}
        )
        assert response.status_code == 200
        assert "category" in response.json()
        assert "priority" in response.json()
        assert "confidence" in response.json()
def test_empty_text():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"text": ""}
        )
        assert response.status_code == 422
def test_invalid_input():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"message": "login problem"}
        )
        assert response.status_code == 422
