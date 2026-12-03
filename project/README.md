# VK MARCO · финальный проект

Актуальное решение с дообученным MiniLM и CatBoost получило **0,6348 nDCG@10** на локальном контроле. [Код и воспроизведение](neural/README.md) · [Файл для Kaggle](neural/submission.csv) · [Отчёт](neural/REPORT.md) · [Презентация](neural/MiniLM.pptx)

## Предыдущая версия с CatBoost

Илья Саранцев, Kaggle **ilyasarantsev**. Решение переранжирует страницы для каждого запроса. Для отправки подготовлен [submission.csv](submission.csv). Контрольный результат **0,6119 nDCG@10**, локальный BM25F **0,5948**. Это оценка на 2 181 отложенных запросах. Результат Kaggle пока неизвестен.

[Отчёт и сравнение вариантов](REPORT.md) · [Слайды](VK-MARCO.pptx) · [Устройство кода](CODE_EXPLANATION.md) · [Задание курса](ASSIGNMENT.md) · [Шаблон плана проекта](plan_template.md)

## Данные и окружение

1. Скачайте шесть файлов со страницы [финального соревнования](https://www.kaggle.com/competitions/search-project-vk-ir-hse-fall-2026/data). Для вступления организатор опубликовал [приглашение](https://www.kaggle.com/t/cc1cd78712d742e6873be32536efa54e). Распакуйте архив в `data/project` в корне репозитория. Распакованный корпус занимает около 16,8 ГБ.
2. Выполните команды ниже из корня полного репозитория. Нужен Python 3.12 и CPU. На первом запуске Transformers скачает открытые [веса RuBERT-tiny2](https://huggingface.co/cointegrated/rubert-tiny2/tree/e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae). Ревизия закреплена в коде. При наличии этой ревизии в локальном кэше можно задать `HF_HUB_OFFLINE=1`.

```bash
python3.12 -m venv .venvs/project
source .venvs/project/bin/activate
python -m pip install -r project/requirements.txt
cd project
./solution.py ../data/project --submission_file=run/submission.csv --output-dir run --cache-dir ../data/project-cache
```

Команда обучает варианты на одном разбиении, выбирает лучший по nDCG@10 на выборке подбора и заново обучает его на всей разметке. Новые веса, метрики и CSV сохраняются в `run/`. Исходные результаты эксперимента лежат в `model/` и `submission.csv`. Файл вывода содержит `ObjectId,Score`, по одной строке на каждый объект в исходном порядке.

## Воспроизведение из весов

Веса обученного ранжировщика лежат в [model](model/). При первом прогоне можно сразу использовать их, чтобы пропустить обучение. Кэш признаков необязателен. Команды выполняются из папки `project`.

```bash
./solution.py ../data/project --model-dir model --submission_file=replayed.csv --cache-dir ../data/project-cache
python -c "from pathlib import Path; assert Path('replayed.csv').read_bytes() == Path('submission.csv').read_bytes()"
python analyze.py ../data/project --cache-dir ../data/project-cache --run model
```

Последняя команда заново обучает победителя на исходной обучающей части и проверяет его на независимом контроле, строит график и сохраняет разбор конкретного запроса. Точное сравнение файлов проверено в окружении эксперимента. Численные библиотеки на другой платформе могут дать небольшие отличия в младших знаках.

## Ресурсы и результат

Полный запуск без готовых признаков на Apple M4 Pro занял **19,1 мин** на CPU при пике памяти **1,46 ГиБ RSS**. Для RuBERT и обучения CatBoost заданы четыре потока. GPU не требуется. Дополнительно к распакованным данным понадобятся место для окружения Python, весов энкодера и примерно 46 МиБ для кэша признаков.

Конфигурация сабмишна — CatBoost с окнами и RuBERT. Проверены все 63 546 идентификаторов и конечность оценок. SHA-256 файла `submission.csv` равен `46703e520d3197ef4a98ac50c1f7e7f9084a44d607277416fb07392836459899`.
