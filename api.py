from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from modeling import load_model


class Flower(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    sepal_len: float = Field(gt=0)
    sepal_wid: float = Field(gt=0)
    petal_len: float = Field(gt=0)
    petal_wid: float = Field(gt=0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/predict")
def predict(flower: Flower, request: Request):
    row = pd.DataFrame([flower.model_dump()])
    prediction = request.app.state.model.predict(row)[0]
    return {"prediction": str(prediction)}
