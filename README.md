# Определение вида ириса

Модель определяет вид цветка по длине и ширине чашелистика и лепестка. Источник — [CSV в публичном S3-бакете H2O](https://h2o-public-test-data.s3.amazonaws.com/smalldata/iris/iris_wheader.csv). В таблице 150 наблюдений, по 50 каждого вида. Первые четыре столбца содержат размеры в сантиметрах, последний столбец `class` — название вида.

## Запуск с Docker Compose

Из корня проекта выполните команду (нужны Docker с Compose v2 и доступ в интернет).

```bash
docker compose up --build
```

Сервис `train` читает CSV через boto3, обучает модель и записывает `/models/model.pkl` в именованный том `models`. После завершения обучения с кодом 0 стартует `api`. Он открывает тот же том в режиме чтения и загружает модель один раз при старте.

В другом терминале отправьте запрос:

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"sepal_len":5.1,"sepal_wid":3.5,"petal_len":1.4,"petal_wid":0.2}'
```

Ответ: `{"prediction":"Iris-setosa"}`. Форму для ручной проверки можно открыть по адресу http://localhost:8000/docs. Для остановки выполните `docker compose down`.

## Обучение и оценка

В обучающей выборке 120 цветков, в тестовой — 30. Разбиение стратифицировано по виду, `random_state=42`. В Pipeline два шага: стандартизация четырёх числовых признаков и многоклассовая логистическая регрессия. Средние значения и стандартные отклонения вычисляются на обучающей выборке.

На тестовой выборке модель верно определила вид 28 цветков из 30. Accuracy = 0,933, macro-F1 = 0,933. Macro-F1 — среднее F1 трёх видов с равным весом.

## Ноутбуки и локальный запуск

Команды для macOS/Linux, Python 3.12, из корня проекта:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab
```

Откройте любой из двух ноутбуков и выполните все ячейки сверху вниз.

| Файл | Содержание |
| --- | --- |
| 01_training.ipynb | Чтение данных, разбиение, стандартизация, обучение и матрица ошибок |
| 02_pipeline.ipynb | Обучение Pipeline, запись в artifacts/model.pkl и проверка предсказаний после загрузки |
| data.py | Чтение из S3 через boto3 и стратифицированное разбиение |
| modeling.py | Создание Pipeline, метрики, сохранение и загрузка |
| train.py | Запуск обучения без Jupyter |
| api.py | Схема входных данных и обработчик POST /predict |
| Dockerfile.train, Dockerfile.api | Сборка образов обучения и API |
| compose.yaml | Порядок запуска сервисов и общий том |
| requirements.txt | Зависимости обоих сервисов |

Чтобы проверить API без Docker, выполните в активированном окружении:

```bash
python train.py
python -m uvicorn api:app --port 8000
```

## Настройка S3

При первом запуске ничего настраивать не нужно. Для своего бакета задайте переменные в оболочке. При запуске Compose их также можно записать в файл `.env` рядом с `compose.yaml`. Для ноутбука и локального скрипта используйте переменные оболочки.

| Переменная | Значение по умолчанию или назначение |
| --- | --- |
| S3_BUCKET | h2o-public-test-data |
| S3_KEY | smalldata/iris/iris_wheader.csv |
| S3_UNSIGNED | true для анонимного чтения, false для подписанного запроса |
| S3_ENDPOINT_URL | Адрес S3-совместимого сервиса. Для AWS оставьте пустым |
| AWS_DEFAULT_REGION | us-east-1 |
| AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY | Ключи для закрытого объекта |
| AWS_SESSION_TOKEN | Токен при использовании временных ключей |

При замене источника сохраните заголовки CSV: `sepal_len,sepal_wid,petal_len,petal_wid,class`. Endpoint должен быть доступен из контейнера обучения.

## ДЗ2

Для каждого блока активируйте окружение Python из раздела локального запуска и установите зависимости указанной командой.

### Эксперименты MLflow

```bash
python -m pip install -r requirements-mlflow.txt jupyterlab
python -m jupyterlab
```

Выполните все ячейки `03_mlflow.ipynb`. Он сравнивает логистическую регрессию при `C=0.1`, `1` и `10` на одной тестовой выборке. MLflow записывает параметры, accuracy, macro-F1 и обученные Pipeline в `artifacts/mlflow/`. Последняя ячейка показывает результаты текущего выполнения. Для чтения Iris нужен доступ к S3.

### Тесты

```bash
python -m pip install -r requirements-test.txt
pytest -q
```

Тесты проверяют загрузку данных через подменённый S3-клиент, разбиение, преобразования Pipeline, сохранение модели и `POST /predict`. GitHub Actions запускает эти же проверки при push и pull request со стандартным Python 3.12. Тесты работают без S3, Docker и MLflow.

### Сравнение предсказаний в Streamlit

```bash
python -m pip install -r requirements-streamlit.txt
streamlit run app.py
```

Загрузите базовый и новый CSV в UTF-8. Каждый файл должен содержать столбец `prediction` с одной меткой класса в каждой строке, например:

```csv
prediction
Iris-setosa
Iris-versicolor
Iris-versicolor
```

Приложение показывает размер выборок, число классов, количество и долю предсказаний по классам, а также изменение долей в процентных пунктах. Знаменатель каждой доли — размер соответствующей выборки.
