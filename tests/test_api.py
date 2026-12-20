from unittest.mock import Mock

from fastapi.testclient import TestClient

import api
from data import FEATURES


def test_predict_uses_loaded_pipeline(monkeypatch):
    model = Mock()
    model.predict.return_value = ["Iris-setosa"]
    load_model = Mock(return_value=model)
    monkeypatch.setattr(api, "load_model", load_model)
    flower = dict(zip(FEATURES, [5.1, 3.5, 1.4, 0.2]))

    with TestClient(api.app) as client:
        response = client.post("/predict", json=flower)
        invalid = client.post("/predict", json={**flower, "petal_len": 0})

    assert response.status_code == 200
    assert response.json() == {"prediction": "Iris-setosa"}
    assert invalid.status_code == 422
    load_model.assert_called_once_with()
    model.predict.assert_called_once()
    assert model.predict.call_args.args[0].to_dict("records") == [flower]
