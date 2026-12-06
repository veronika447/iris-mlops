import os
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def evaluate(model, X, y):
    pred = model.predict(X)
    return {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro")}


def model_path():
    return Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))


def save_model(model):
    path = model_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
        try:
            pickle.dump(model, tmp)
            tmp.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
    return path


def load_model(path=None):
    with (path or model_path()).open("rb") as stream:
        return pickle.load(stream)
