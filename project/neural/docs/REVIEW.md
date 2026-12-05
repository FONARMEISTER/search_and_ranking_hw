# Review of the MiniLM reranker

The previous CatBoost project is preserved in commit `93661d080801ba646d70c89747ce5b7b9cc`. The reviewed neural experiment uses source revision `1427fd652930e4ba29e8149678df786c240d8825`. [The run manifest](../model/metrics.json) identifies the data, feature schema, selected checkpoint, parent weights and delivered CSV by digest.

## Independent technical reviews

Two independent read-only reviewers, `neural_technical_a` and `neural_technical_b`, inspected the specification, English explanation, implementation and available evidence. Their initial findings covered three reproducibility issues. The following fixes were included in the delivered run.

- Changing neural input preparation could previously leave a checkpoint eligible for replay. The cache key and checkpoint manifest now identify the preprocessing and activation schema, which replay checks.
- Reading the parent manifest twice could associate an inference run with inconsistent parent weights if the manifest changed concurrently. A run now reads it once and checks the corresponding CatBoost digest.
- Independently replacing the CSV and run manifest could leave stale output undetected after an interrupted run. The writer now records the digest of the emitted CSV in the manifest, so the pair can be verified.

Both reviewers returned for a focused read-only recheck. They verified the fixes and checked the saved metrics, identity and ordering of the submission rows, file digests, and the original-versus-tuned comparison on the same control queries. Neither reported a remaining actionable technical finding. Neither independently repeated the full training run.

## Checks run by the implementer

- Exercised the training path on a small input before the full run. During the uncached full encoder pass, compared split and original model logits on the first batch of each shard.
- Ran ten epochs on Apple M4 Pro (PyTorch MPS). Each epoch covered exactly 322,486 pairs from 10,181 fit queries. Of the ten trained states, epoch 9 maximized standalone validation nDCG@10.
- Compared the frozen and tuned models on the same 2,181 control queries in [the ablation](../model/tuning_effect.json). The paired query bootstrap supports a positive local change. The previously reported control set is reused.
- Replayed test scoring from the saved checkpoint and compared the two CSV files byte for byte. Verified all 63,546 IDs against the competition files and checked that every score was finite.
- Exported the presentation, re-imported the PowerPoint, checked its content and native results table, rendered all seven slides, and inspected the resulting pages.

The official competition score requires an evaluation by Kaggle.

## Reader review

The fresh-context reviewer `neural_reader` read the README, report, English code explanation, figure captions, all seven slides and speaker notes. The reviewer inspected the rendered deck, original illustrations and learning curve alongside the assignment, prior baseline, code and saved measurements. Three local clarifications were requested and incorporated.

- The README and report distinguish disk caches, host process RSS and first-run work. On macOS, a separate measured replay took 11.94 seconds with a maximum RSS of 1,500,397,568 bytes. The replay matched the provided CSV exactly. The cold-run and full-training peak memory was not measured.
- The validation curve now uses uniform 0.001 tick spacing, which is exactly representable at the displayed precision.
- Slide 6 names both comparison pairs and displays the gains from neural fine-tuning and from the final blend versus the prior CatBoost. Slide 7 includes measured runtime by stage.

The updated PowerPoint passed package, layout and re-import checks. The implementer inspected the rendered changes. The same reader rechecked the local corrections in the README, report, figure, final slides and notes and reported all three questions resolved.

## Revision adding the CatBoost baseline

The seven-slide deck now introduces the ranking task and the measured CatBoost baseline before presenting MiniLM. Slide 3 reports all four baseline variants on the common holdout. Slide 7 compares the original and fine-tuned MiniLM, CatBoost, and the final blend. Both results tables were checked against the saved measurements and the rendered slides were inspected. The PPTX is 3,732,998 bytes, compared with 3,733,517 bytes previously.

The fresh reader `baseline_deck_reader` checked the deck, notes, rendered pages, illustrations, both experiment reports, their READMEs and technical explanations, course brief, implementation and metrics. The reviewer asked for more precise descriptions of the second page in the example and the exact boundary of the frozen network. The notes on slides 2 and 5 were corrected and the reader confirmed both questions were resolved.

## Проверка готового решения по импортированным скиллам

Объект повторной проверки — финальное решение из `4dfc3eb`, его [ретроспективная спецификация](SPEC.md), [английское описание](CODE_EXPLANATION.md), код, файлы весов и конкурсный CSV. Скиллы `spec-implement-review` и `multimodal-human-review` скопированы со всеми сопутствующими файлами из репозитория `multimodal` в корневой `.agents/skills/` этого репозитория. Все четыре файла совпадают с источником побайтно.

### Независимая техническая проверка

| Рецензент | Замечание | Исправление и проверка |
|---|---|---|
| `audit_ranker_a` | При воспроизведении расхождение SHA-256 CSV можно было пропустить. | Добавлен `--strict-replay`. Выход проверяется до замены целевого файла. В тесте на неверном хеше ранее записанный файл сохранился. При верном хеше совпали все байты. |
| `audit_ranker_b` | Команде в формате ДЗ2 требовались дополнительные обязательные параметры. | Короткая команда загружает опубликованные веса, находит кэши и выбирает устройство. Путь вывода задаётся явно. Команда из README воспроизвела исходный файл. Прежняя команда обучения с указанным каталогом результатов по-прежнему поддерживается. |
| `audit_ranker_b` | Первый запуск нейронного решения с пустым кэшем CatBoost не сохранял извлечённые признаки. | Обе системы используют одну функцию чтения и атомарной записи NPZ. На небольшой матрице проверены создание файла, повторное чтение без повторного извлечения и отказ при неверном числе строк или столбцов. |
| Оба рецензента | Для интерпретации метрик важно указать источник статистик BM25F и статус публичной оценки. | В спецификации указано, что статистики используют неразмеченные тексты всех кандидатов. Критерий Kaggle обозначен отдельно. |

Оба рецензента сверили исправления и не оставили открытых технических замечаний. В независимой проверке NumPy на трёх полных запросах совпал порядок всех 104 кандидатов. Максимальная абсолютная разница баллов между этим расчётом и результатом MPS составила 1,31 × 10⁻⁶.

### Контрольные запуски

- Повторены десять полных эпох из предобученных параметров с готовыми замороженными векторами. Совпали все десять записей истории, SHA-256 головы, выбор эпохи 9 и веса 0,8, контрольные метрики и побайтовое содержимое итогового CSV.
- Воспроизведены результаты в коротком и строгом режимах на Apple MPS. Для всех 63 546 объектов проверены уникальность идентификаторов и совпадение порядка с `objects.csv` и образцом.
- Повторное сравнение исходной и дообученной MiniLM дало побайтно тот же `tuning_effect.json`. Значения nDCG@10 относятся к локальному контролю. Новый результат на Kaggle в рамках проверки не запрашивался.
- После изменения общей функции чтения признаков базовый CatBoost тоже воспроизвёл свой исходный CSV побайтно.

### Отдельная проверка презентации

Рецензент `audit_deck_reader` получил материалы без истории переписки. Он прочитал все семь слайдов с заметками, сверил их с PDF и изображениями страниц, кодом, отчётами, спецификацией и метриками. Исходные оценки и документы примера из выдачи подтверждены по TSV. Рецензент указал на два места:

1. На слайдах 4–5 следовало разграничить CLS в кэше и представление, по которому голова вычисляет балл. Исправлены слайд 5 и заметки к обоим слайдам. Кэш содержит выход последнего блока внимания для первого служебного токена. Голова получает его после финального полносвязного блока.
2. На слайде 7 было неясно, какой прирост даёт само смешивание. На слайде и в заметках теперь раздельно приведены +0,0053 за дообучение, ещё +0,0041 за добавление CatBoost к дообученной MiniLM и +0,0229 для смеси относительно базового CatBoost. Пояснены нормировка баллов внутри запроса и веса 80/20.

Рецензент перепроверил изменённые слайды и заметки по новому PDF и подтвердил закрытие обоих замечаний. В итоговом PPTX семь слайдов. Значения обеих таблиц совпали с предыдущей версией. Рендеры пяти страниц без визуальных правок совпали попиксельно. Размер файла после правок — 3 709 385 байт.

### Постановка задачи и метрика на слайде 2

Слайд задаёт кандидатов D(q), разметку 0–3 и функцию оценки s(q, d). Показаны выигрыш с позиционным дисконтом, нормировка на идеальную выдачу и усреднение по запросам. В заметках есть числовой пример и метод оценки доверительного интервала для парных разностей. Независимый читатель `metric_slide_reader` сверил реализацию nDCG с текстом и попросил уточнить множество кандидатов для IDCG@10. На слайде явно указана сортировка всего D(q) перед выбором первой десятки. Читатель перепроверил итоговую формулировку в PPTX и на рендере и подтвердил закрытие замечания. Остальные шесть слайдов визуально совпали с предыдущей версией.
