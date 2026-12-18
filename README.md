# RAG-сервис

## Запуск

Нужны: [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) (`llama-server`), видеокарта с CUDA. Проверялось на RTX 3050 Laptop 4 ГБ.

### 1. Модели
Скачать (ModelScope, `pip install modelscope`):
```bash
modelscope download --model unsloth/Qwen3.5-2B-GGUF Qwen3.5-2B-Q4_K_M.gguf --local_dir models
modelscope download --model gpustack/bge-m3-GGUF bge-m3-Q4_K_M.gguf --local_dir models
modelscope download --model gpustack/bge-reranker-v2-m3-GGUF bge-reranker-v2-m3-Q4_K_M.gguf --local_dir models
```
Запустить **в трёх отдельных терминалах** и не закрывать. `--host 0.0.0.0` нужен, чтобы контейнеры достучались до хоста:
```bash
# ответы, порт 8080
llama-server -m models/Qwen3.5-2B-Q4_K_M.gguf -ngl 99 -c 8192 -np 1 --reasoning off --host 0.0.0.0 --port 8080

# эмбеддинги, порт 8081
llama-server -m models/bge-m3-Q4_K_M.gguf --embedding -ngl 99 -c 8192 -b 2048 -ub 2048 --host 0.0.0.0 --port 8081

# реранкер, порт 8082
llama-server -m models/bge-reranker-v2-m3-Q4_K_M.gguf --reranking -ngl 99 -c 2048 -np 1 -b 2048 -ub 2048 --host 0.0.0.0 --port 8082
```
Реранкер можно выключить: поставь `RERANKER_ENABLED=false` в `.env`, тогда третий сервер (порт 8082) не нужен. Так же отключается гибридный поиск: `HYBRID_ENABLED=false`.

### 2. Сервис
```bash
git clone --branch feature/rag-02-quality https://github.com/Fakerovi4i/Fastapi_RAG_service.git
cd Fastapi_RAG_service
cp .env.example .env
make up
```
Проверка:
```bash
curl http://localhost:8000/health
```

### 3. Ключи и корпус

Каждый запрос идёт с API-ключом (заголовок `X-API-Key`), ключ привязан к компании. Выдать ключи:
```bash
make create-key COMPANY="Aventro Motors"
make create-key COMPANY="Cendara University"
make create-key COMPANY="CloudWay-24"
make create-key COMPANY="Velvera Technologies"
make create-key COMPANY="ZX Bank"
```
Скопируй `keys.example.json` в `keys.json` и впиши выданные ключи (файл не коммитится). Загрузка корпуса:
```bash
python -m venv .venv
source .venv/bin/activate
pip install httpx
python scripts/upload_corpus.py /path/to/RAG-Multi-Corpus/datasets --keys keys.json
```

### 4. Вопросы
```bash
# ответ со ссылками [1], [2] и списком источников
curl -s -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -H "X-API-Key: <ключ ZX Bank>" \
  -d '{"question": "What awards did ZX Bank win in 2023?"}'

# то же потоком (SSE): события token, затем sources, затем done
curl -N -X POST http://localhost:8000/ask/stream -H "Content-Type: application/json" \
  -H "X-API-Key: <ключ ZX Bank>" \
  -d '{"question": "What awards did ZX Bank win in 2023?"}'

# вопрос не по документам: «Не знаю: в документах этого нет», модель не вызывается
curl -s -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -H "X-API-Key: <ключ ZX Bank>" \
  -d '{"question": "What is the capital of France?"}'
```

### Остановка
```bash
docker compose down
```

## Порог «не знаю» (только векторы)

Порог **0.55**. Подбирался на двух наборах: 1070 вопросов из CSV корпуса и 25 совсем посторонних вопросов («What is the capital of France?»).

| Порог | Вопросов корпуса получат «не знаю» зря | Посторонних дойдёт до модели |
|---|----------------------------------------|---|
| 0.50 | 0.1%                                   | 16% |
| **0.55** | **1.8%**                               | **0%** |
| 0.60 | 6.5%                                   | 0% |

## Качество поиска

Два набора, одинаковый формат (компания, запрос, цитаты):
- **A**: 100 вопросов бенчмарка (4 компании × 25). Берутся только вопросы, у которых хоть одна цитата почти дословно (≥ 80% словесных троек) есть в PDF.
- **B**: 50 коротких поисковых запросов (по 10 на компанию): коды, номера, имена, адреса, написанные как в поисковой строке.

Кусок считается найденным, если в нём есть вся цитата или хотя бы половина её троек слов. Метрики по топ-10, поиск внутри компании запроса.

| Конфигурация | Набор | hit rate@5 | MRR | p50 / p95 | Память GPU | Лучше / хуже |
|---|---|---|---|---|---|---|
| векторы | A | 0.73 | 0.606 | 34 / 56 мс | 1815 МиБ | - |
| гибрид на ts_rank | A | 0.72 | 0.580 | 82 / 151 мс | 1815 МиБ | 18 / 22 |
| гибрид с IDF | A | 0.78 | 0.607 | 104 / 163 мс | 1815 МиБ | 22 / 17 |
| векторы + реранкер | A | 0.79 | 0.699 | 639 / 916 мс | 2154 МиБ | 26 / 6 |
| гибрид с IDF + реранкер | A | 0.82 | 0.695 | 712 / 996 мс | 2154 МиБ | 27 / 7 |
| векторы | B | 0.84 | 0.760 | 32 / 85 мс | 1815 МиБ | - |
| гибрид на ts_rank | B | 0.96 | 0.895 | 81 / 126 мс | 1815 МиБ | 10 / 1 |
| гибрид с IDF | B | 0.98 | 0.909 | 78 / 124 мс | 1815 МиБ | 13 / 0 |
| векторы + реранкер | B | 0.96 | 0.940 | 613 / 825 мс | 2154 МиБ | 13 / 0 |
| гибрид с IDF + реранкер | B | 1.00 | 0.965 | 652 / 871 мс | 2154 МиБ | 15 / 0 |

## Порог «не знаю» при гибриде и реранкере

Примеры из ревью (с нужным куском на первом месте у всех, кроме последнего, где «нужного» нет):

| Запрос (компания) | Должен знать | Балл реранкера | Косинус | Доля слов |
|---|---|---|---|---|
| fuel surcharge waiver card (ZX Bank) | да | 1.46 | 0.52 | 1.00 |
| fuel surcharge waiver (ZX Bank) | да | 0.04 | 0.42 | 1.00 |
| Velvera Pencil double-tap eraser (Velvera) | да | 3.64 | 0.61 | 1.00 |
| stylus eraser (Velvera) | да | −4.38 | 0.47 | 0.56 |
| What is the capital of France? (CloudWay-24) | нет | 0.77 | 0.36 | 0.00 |

### Подбор правила

Данные подбора: запросы наборов B и C (101 запрос, из них у 92 верный кусок стоит первым) и 50 посторонних вопросов из `scripts/offtopic_questions.txt` и `scripts/sets/offtopic_questions_2.txt`, каждый от имени каждой из 5 компаний (250 проверок). Скрипт: `scripts/show_signals.py`.

| Правило | Съедено из 92 найденных | Посторонних дошло из 250 | Примеры ревью (по порядку таблицы) |
|---|---|---|---|
| балл реранкера ≥ 0 (было) | 2 | 2 | да да да нет да |
| доля слов ≥ 0.55 | 8 | 0 | да да да да нет |
| **балл реранкера ≥ 1.0 или доля слов ≥ 0.55** | **2** | **0** | **да да да да нет** |
| (≥ 1.0 и доля ≥ 0.3) или доля ≥ 0.55 | 2 | 0 | да да да да нет |

### Проверка на свежих данных

Эти данные не использовались при выборе правила, и проверка выполнена один раз:

| Что проверялось | Данные | Результат |
|---|---|---|
| «не знаю» среди найденных коротких запросов своими словами | `scripts/sets/short.jsonl`, 10 запросов, у 9 нужный кусок в выдаче | **3 из 9** |
| посторонние вопросы, решение `Retriever` | `scripts/sets/offtopic_questions_3.txt`, 10 вопросов × 5 компаний | 0 из 50 |
| посторонние вопросы через `/ask`, ответ модели | те же 50 и старый список (25 × 5 = 125) | модель по существу не ответила ни разу (`scripts/ask_offtopic.py`) |

### Ограничения этого решения

- Порог доли слов 0.55 лежит в узкой щели между 0.51 (самый высокий среди посторонних) и 0.56 («stylus eraser») и выбран по тем же данным, на которых проверялся. На свежих данных всего 10 запросов, поэтому оценку нужно читать как ориентировочную.
- Правило выбрано в пользу безопасности: ответ не по теме со ссылкой на документ хуже, чем «не знаю», потому что пользователь верит ссылке. Цена: часть коротких запросов своими словами остаётся без ответа.
- Режим без реранкера остаётся на косинусе 0.55 и на коротких запросах не перемерялся.

## Замеры скорости

RTX 3050 Laptop 4 ГБ, Qwen3.5-2B Q4_K_M. На каждую строку 10 разных вопросов, кэш промпта выключен. TTFT: время до первого токена.

| Кусков | Токенов в промпте | TTFT (медиана) |
|---|-------------------|----------------|
| 2 | 444               | 183 мс         |
| 3 | 591               | 277 мс         |
| 5 | 869               | 360 мс         |

**Что ограничивает скорость: контекст читается со скоростью 3000 ток/с, ответ генерируется 104 ток/с. Время всего ответа задаёт генерация.**

## Повторить замеры

Нужно: сервис поднят (`make up`), корпус загружен, модели запущены. Корпус лежит вне репозитория: по умолчанию ищется в `../RAG-Multi-Corpus`, другой путь задаётся через `CORPUS_DIR`. Папка монтируется в контейнер только на время замера.

```bash
make tune      CORPUS_DIR=/path/to/RAG-Multi-Corpus   # порог «не знаю» по косинусу (нужна bge-m3)
make eval-docs CORPUS_DIR=/path/to/RAG-Multi-Corpus   # hit@k: нужный документ в выдаче (нужна bge-m3)
make bench     CORPUS_DIR=/path/to/RAG-Multi-Corpus   # время до первого слова при 2, 3 и 5 кусках (нужны обе модели)
```

Замеры качества поиска (нужны bge-m3 и, для реранкера, bge-reranker). Наборы лежат в `scripts/sets/`, старые посторонние вопросы для подбора порога в `scripts/offtopic_questions.txt`:

```bash
# набор A собирается из CSV корпуса (в репозитории уже лежит scripts/sets/bench.jsonl)
make build-bench CORPUS_DIR=/path/to/RAG-Multi-Corpus

# hit rate@5, MRR, p50/p95 и «лучше / хуже, чем векторы»
make eval SET=scripts/sets/bench.jsonl  CONFIG=vector            # сначала векторы: это база для сравнения
make eval SET=scripts/sets/bench.jsonl  CONFIG=hybrid_idf_rerank
make eval SET=scripts/sets/search.jsonl CONFIG=vector
make eval SET=scripts/sets/search.jsonl CONFIG=hybrid_idf_rerank
```

Конфигурации: `vector`, `hybrid_rank`, `hybrid_idf`, `vector_rerank`, `hybrid_idf_rerank`.

Важно: колонка «лучше / хуже» сравнивает с запуском `CONFIG=vector` на том же наборе, поэтому его делают первым.

Решение «знаю / не знаю»:

```bash
# три сигнала (балл реранкера, косинус, доля слов) и проверка правил на найденных и посторонних
docker compose exec -T api python -m scripts.show_signals --found scripts/sets/search.jsonl scripts/sets/holdout.jsonl --offtopic scripts/offtopic_questions.txt scripts/sets/offtopic_questions_2.txt

# «не знаю» среди найденных и посторонние, дошедшие до модели (решает настоящий Retriever)
docker compose exec -T api python -m scripts.count_unknown scripts/sets/short.jsonl scripts/sets/offtopic_questions_3.txt --hybrid --rerank

# что отвечает модель на посторонние вопросы через /ask (нужен keys.json, запуск на хосте)
python scripts/ask_offtopic.py scripts/sets/offtopic_questions_3.txt --keys keys.json
```

`scripts/tune_signals.py` это первая версия подбора (порог только по баллу реранкера), на неё опираются таблица порогов и комментарии ревью выше.

## Известные ограничения

- **Outbox не реализован.** Если процесс упадёт между `commit` документа и постановкой задачи в Redis, документ останется в `pending`.
- **Ключи хранятся в базе как есть, без хэша.** Утечка базы раскроет рабочие ключи. Исправление: хранить sha256 и сравнивать хэш.
- **Интеграционные тесты** (`pytest -m integration`, нужен Postgres) в CI не запускаются.
- **«Не знаю» на коротких запросах своими словами:** на свежей проверке 3 из 9 найденных запросов остались без ответа (см. раздел про порог). Правило выбрано в пользу безопасности.
чужие куски, у небольшой компании останется меньше top_k кусков, а то и ноль: все ближайшие окажутся чужими. Поэтому условие `company = ...` стоит прямо в SQL до `LIMIT`. Для векторного индекса HNSW это дополнительно требует `hnsw.iterative_scan` (pgvector 0.8+): индекс продолжает поиск, пока после фильтра не наберётся нужное число. На нашем маленьком корпусе разницу воспроизвести не удалось (планировщик идёт мимо HNSW), настройка оставлена как страховка. Тест `test_company_filter_is_applied_before_limit` ловит перенос фильтра после `LIMIT`.
