# Ранжирование страниц VK MARCO

**Финальный файл для Kaggle** — [submission.csv от GTE, обученной на всех 14 543 размеченных запросах](experiments/base-rerankers/results/gte-base/full-fit/submission.csv). [Как повторить обучение и экспортировать финальный CSV](experiments/base-rerankers/docs/full-fit/CODE_EXPLANATION.md)

Илья Саранцев, Kaggle **ilyasarantsev**. Для каждого поискового запроса упорядочиваем заданные страницы по релевантности. Первая версия использует CatBoost. Во второй версии многоязычная MiniLM-L12 совместно читает запрос и страницу. На общей валидации она получила 0,6344 nDCG@10 против 0,6064 у CatBoost. В исходном сравнении для Kaggle выбрали MiniLM-L12.

При выборе модели и числа эпох использовали 11 634 запроса для обучения и 2 909 для валидации. В отдельном тесте Kaggle 63 546 пар для 2 000 запросов.

[Сравнение качества и скорости, инструкции по запуску](comparison/README.md) · [Сабмишн MiniLM-L12](comparison/submission.csv) · [Условия проекта](course/ASSIGNMENT.md)

[Эксперимент с двумя компактными ранжировщиками и обоснование выбора моделей](experiments/compact-rerankers/README.md)

В следующем эксперименте Alibaba GTE получила 0,6372 nDCG@10. Разница с MiniLM-L12 на валидации составила +0,0028. Для проверки на Kaggle подготовлен отдельный файл GTE. [Сравнение с BGE и MiniLM-L12](experiments/base-rerankers/README.md) · [Сабмишн GTE после обучения на 80%](experiments/base-rerankers/results/gte-base/submission.csv)
