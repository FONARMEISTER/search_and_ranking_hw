# Дообучение MiniLM для ранжирования VK MARCO

Илья Саранцев, Kaggle **ilyasarantsev**. Тест состоит из 63 546 пар запроса и страницы. Для каждой пары кросс-энкодер совместно читает запрос, заголовок и выбранный фрагмент страницы. Код, веса и отчёт прежнего решения находятся в [каталоге CatBoost](../baseline/). Его исходная версия сохранена в [отдельном коммите](https://github.com/FONARMEISTER/search_and_ranking_hw/commit/93661d080801ba646d70c89747ce5b9df5b7b9cc).

## Данные и веса

Скачайте архив с [Kaggle](https://www.kaggle.com/competitions/search-project-vk-ir-hse-fall-2026/data) и распакуйте в `data/project` в корне репозитория. Нужны все файлы конкурса, включая корпус страниц. Веса открытого кросс-энкодера [опубликованы под Apache 2.0](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/tree/1427fd652930e4ba29e8149678df786c240d8825). Эта ревизия обучена авторами на многоязычном MS MARCO. Для нашего дообучения используются только оценки финального конкурса VK MARCO. Исходные веса и токенизатор автоматически загружаются с Hugging Face и могут быть заранее сохранены в локальном кэше. Параметр `--source /path/to/snapshot` позволяет использовать полную локальную копию этой ревизии.

## Запуск в полном репозитории

Команды ниже выполняются из корня репозитория в окружении Python 3.12. Пример использует Apple GPU (`mps`). Доступны также `cuda` и `cpu`. Для вычисления признаков предыдущего CatBoost потребуется также закреплённый в [его инструкции](../baseline/README.md) RuBERT-tiny2, если кэш признаков ещё не подготовлен.

```bash
python3.12 -m venv .venvs/project
source .venvs/project/bin/activate
python -m pip install -r project/neural/requirements.txt
python project/neural/solution.py data/project \
  --cache data/neural-cache --baseline-cache data/project-cache --device mps \
  --output-dir data/neural-retrain --submission_file data/neural-retrain/submission.csv
```

На Apple M4 Pro подготовка текстов заняла 4,9 мин, вычисление векторов MiniLM — 9,1 мин, запуск с готовыми кэшами — 1,7 мин. Кэш MiniLM занимает около 575 МиБ на диске. При первом запуске добавится расчёт признаков CatBoost, если его кэш пуст. Повторное получение CSV из готовых весов и кэшей заняло 11,94 с с пиком RSS процесса 1,40 ГиБ. Пик памяти полного обучения не измерялся.

Команда обучает модель десять полных эпох, оценивает каждую на валидации и сохраняет лучшие веса. Перебор веса двух моделей использует ту же валидацию. Отложенная контрольная часть служит для сравнения уже выбранных моделей. Для повторного расчёта тестовых баллов из опубликованных весов выполните:

```bash
python project/neural/solution.py data/project --replay \
  --cache data/neural-cache --baseline-cache data/project-cache --device mps \
  --output-dir project/neural/model --submission_file data/neural-replay.csv
```

Проверенный сабмишн находится в [submission.csv](submission.csv). [Отчёт](REPORT.md) содержит результаты по эпохам и сравнение с предыдущим решением. [Слайды](MiniLM.pptx) содержат заметки докладчика. [Техническое описание](docs/CODE_EXPLANATION.md) объясняет границу замороженной части и параметры обучения. Значения в младших разрядах могут различаться между вычислительными устройствами.

Для отдельной проверки вклада дообучения выполните:

```bash
python project/neural/compare.py data/project --cache data/neural-cache --device mps --run project/neural/model
```

Команда сравнивает исходную и сохранённую нейросеть на контрольных запросах, проверяет совпадение метрики выбранной эпохи и записывает `tuning_effect.json`.
