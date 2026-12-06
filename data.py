import os
from contextlib import closing

import boto3
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config
from sklearn.model_selection import train_test_split

FEATURES = ["sepal_len", "sepal_wid", "petal_len", "petal_wid"]
TARGET = "class"


def read_data():
    unsigned = os.getenv("S3_UNSIGNED", "true").lower() == "true"
    client = boto3.client(
        "s3",
        region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
        endpoint_url=os.getenv("S3_ENDPOINT_URL") or None,
        config=Config(signature_version=UNSIGNED if unsigned else "s3v4"),
    )
    response = client.get_object(
        Bucket=os.getenv("S3_BUCKET", "h2o-public-test-data"),
        Key=os.getenv("S3_KEY", "smalldata/iris/iris_wheader.csv"),
    )
    with closing(response["Body"]) as stream:
        return pd.read_csv(stream)


def split_data(frame):
    return train_test_split(
        frame[FEATURES], frame[TARGET], test_size=0.2,
        stratify=frame[TARGET], random_state=42,
    )
