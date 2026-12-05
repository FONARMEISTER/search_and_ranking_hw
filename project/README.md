# Финальный проект · VK MARCO

Илья Саранцев, Kaggle **ilyasarantsev**. Дообученный MiniLM и CatBoost переранжируют страницы для каждого запроса. Их комбинация получила **0,6348 nDCG@10** на 2 181 локальном контрольном запросе.

**[Скачать submission.csv](neural/submission.csv)** · **[Открыть презентацию](neural/MiniLM.pptx)** · **[Воспроизвести результат](neural/README.md)**

| Решение | nDCG@10 на контроле | Материалы |
|---|---:|---|
| [MiniLM + CatBoost](neural/) | **0,6348** | [Отчёт и кривая обучения](neural/REPORT.md) · [Веса и метрики](neural/model/) |
| [CatBoost с BM25F и RuBERT](baseline/) | 0,6119 | [Базовый эксперимент](baseline/README.md) · [Отчёт](baseline/REPORT.md) · [Веса и метрики](baseline/model/) |

У каждой версии свои код, веса, отчёт, слайды и CSV. Общий модуль [features.py](features.py) вычисляет признаки CatBoost, которые используются в обоих решениях. Условия конкурса и план защиты находятся в каталоге курса: [задание](course/ASSIGNMENT.md) · [шаблон плана](course/plan_template.md).

В заметках базовой презентации CatBoost пути к исходным измерениям соответствуют [версии репозитория на момент подготовки базовых слайдов](https://github.com/FONARMEISTER/search_and_ranking_hw/tree/9eafc37/project).
