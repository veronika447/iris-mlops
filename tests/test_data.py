from io import BytesIO
from unittest.mock import Mock

import pandas as pd
import pytest
from botocore import UNSIGNED

import data


@pytest.fixture
def flowers():
    rows = [
        [float(size + offset) for offset in range(4)] + [species]
        for species, start in [("Iris-setosa", 1), ("Iris-versicolor", 11)]
        for size in range(start, start + 5)
    ]
    return pd.DataFrame(rows, columns=[*data.FEATURES, data.TARGET])


def test_read_data(monkeypatch, flowers):
    monkeypatch.setenv("S3_BUCKET", "iris-data")
    monkeypatch.setenv("S3_KEY", "inputs/iris.csv")
    monkeypatch.setenv("S3_UNSIGNED", "true")
    monkeypatch.setenv("S3_ENDPOINT_URL", "http://s3.example.test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    body = BytesIO(flowers.to_csv(index=False).encode())
    client = Mock()
    client.get_object.return_value = {"Body": body}
    create_client = Mock(return_value=client)
    monkeypatch.setattr(data.boto3, "client", create_client)

    pd.testing.assert_frame_equal(data.read_data(), flowers)

    client.get_object.assert_called_once_with(Bucket="iris-data", Key="inputs/iris.csv")
    args, options = create_client.call_args
    assert args == ("s3",)
    assert options["endpoint_url"] == "http://s3.example.test"
    assert options["region_name"] == "us-east-1"
    assert options["config"].signature_version is UNSIGNED
    assert body.closed


def test_split_data_is_stratified_and_disjoint(flowers):
    X_train, X_test, y_train, y_test = data.split_data(flowers)

    assert list(X_train.columns) == list(X_test.columns) == data.FEATURES
    assert set(X_train.index).isdisjoint(X_test.index)
    assert len(X_train) == 8
    assert len(X_test) == 2
    assert y_train.value_counts().to_dict() == {"Iris-setosa": 4, "Iris-versicolor": 4}
    assert y_test.value_counts().to_dict() == {"Iris-setosa": 1, "Iris-versicolor": 1}
