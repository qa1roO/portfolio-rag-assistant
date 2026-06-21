# Суммаризация новостных статей

Проект по автоматической суммаризации новостных статей с использованием модели `facebook/bart-large-cnn` и датасета CNN/DailyMail.

## О проекте

В проекте реализован полный NLP-пайплайн:

* загрузка и обработка данных;
* генерация кратких аннотаций для новостных статей;
* оценка качества с помощью метрик ROUGE;
* анализ результатов и ошибок модели.

## Стек

* Python
* PyTorch
* Hugging Face Transformers
* Hugging Face Datasets
* Pandas
* Jupyter Notebook

## Результаты

Оценка на 200 примерах из тестовой выборки CNN/DailyMail:

| Метрика    | Значение |
| ---------- | -------: |
| ROUGE-1    |    0.340 |
| ROUGE-2    |    0.144 |
| ROUGE-L    |    0.247 |
| ROUGE-Lsum |    0.287 |

## Структура проекта

```text
notebooks/
  pipeline.ipynb

src/
  inference.py
  evaluate.py

reports/
  evaluation_results.csv
  rouge_metrics.csv

requirements.txt
README.md
```

## Запуск

Установка зависимостей:

```bash
pip install -r requirements.txt
```

Суммаризация текста:

```bash
python -m src.inference --text "Ваш текст"
```

Оценка модели:

```bash
python -m src.evaluate --sample-size 200
```

## Что демонстрирует проект

* работу с современными NLP-моделями;
* использование Hugging Face Ecosystem;
* оценку качества моделей генерации текста;
* построение воспроизводимого ML-пайплайна.
