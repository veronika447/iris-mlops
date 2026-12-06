import json

from data import read_data, split_data
from modeling import build_pipeline, evaluate, save_model


def main():
    X_train, X_test, y_train, y_test = split_data(read_data())
    model = build_pipeline().fit(X_train, y_train)
    print(json.dumps(evaluate(model, X_test, y_test)))
    print(f"Модель сохранена в {save_model(model)}")


if __name__ == "__main__":
    main()
