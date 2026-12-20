import pandas as pd
import streamlit as st


def read_predictions(upload):
    frame = pd.read_csv(upload, encoding="utf-8-sig", dtype={"prediction": "string"})
    if "prediction" not in frame.columns:
        raise ValueError("В CSV нужен столбец prediction.")

    predictions = frame["prediction"].str.strip()
    if predictions.empty or predictions.isna().any() or predictions.eq("").any():
        raise ValueError("Добавьте хотя бы одну строку и заполните prediction для каждой строки.")
    return predictions


def render():
    st.title("Распределение предсказаний Iris")
    st.caption("Загрузите два CSV со столбцом prediction, содержащим предсказанный вид ириса.")
    baseline_column, current_column = st.columns(2)
    baseline_file = baseline_column.file_uploader("Базовая выборка", type="csv")
    current_file = current_column.file_uploader("Новая выборка", type="csv")

    samples = {}
    for label, upload, column in (
        ("Базовая", baseline_file, baseline_column),
        ("Новая", current_file, current_column),
    ):
        if upload is None:
            continue
        try:
            samples[label] = read_predictions(upload)
        except (ValueError, UnicodeError, pd.errors.ParserError) as error:
            column.error(f"Не удалось прочитать CSV. {error}")
            continue
        column.metric("Число объектов", len(samples[label]))
        column.caption(f"Число классов: {samples[label].nunique()}")

    if not samples:
        return

    counts = pd.DataFrame(
        {label: sample.value_counts() for label, sample in samples.items()}
    ).fillna(0).astype(int).sort_index()
    counts.index.name = "Класс"
    shares = counts.div(counts.sum(axis=0), axis=1).mul(100)
    st.bar_chart(counts, stack=False, x_label="Класс", y_label="Число объектов")
    st.bar_chart(shares, stack=False, x_label="Класс", y_label="Доля в выборке, %")

    if len(samples) == 2:
        difference = shares["Новая"] - shares["Базовая"]
        st.dataframe(shares.assign(**{"Изменение, п.п.": difference}).round(2))


if __name__ == "__main__":
    render()
