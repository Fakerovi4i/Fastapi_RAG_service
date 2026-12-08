# RAG-сервис

Сервис на FastAPI: принимает документы (PDF, DOCX, MD), отвечает на вопросы со ссылками на источники. База знаний: RAG-Multi-Corpus.

## Запуск

Нужны: [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) (`llama-server`), видеокарта с CUDA. Проверялось на RTX 3050 Laptop 4 ГБ.

### 1. Модели
Скачать (ModelScope, `pip install modelscope`):
```bash
modelscope download --model unsloth/Qwen3.5-2B-GGUF Qwen3.5-2B-Q4_K_M.gguf --local_dir models
modelscope download --model gpustack/bge-m3-GGUF bge-m3-Q4_K_M.gguf --local_dir models
```
Запустить **в двух отдельных терминалах** и не закрывать. `--host 0.0.0.0` нужен, чтобы контейнеры достучались до хоста:
```bash
# ответы, порт 8080
llama-server -m models/Qwen3.5-2B-Q4_K_M.gguf -ngl 99 -c 8192 -np 1 --reasoning off --host 0.0.0.0 --port 8080

# эмбеддинги, порт 8081
llama-server -m models/bge-m3-Q4_K_M.gguf --embedding -ngl 99 -c 8192 -b 2048 -ub 2048 --host 0.0.0.0 --port 8081
```

### 2. Сервис
```bash
git clone --branch feature/rag-01-service https://github.com/Fakerovi4i/Fastapi_RAG_service.git
cd Fastapi_RAG_service
cp .env.example .env
make up
```
Проверка:
```bash
curl http://localhost:8000/health
```

### 3. Корпус

```bash
python -m venv .venv
source .venv/bin/activate
pip install httpx
python scripts/upload_corpus.py /path/to/RAG-Multi-Corpus/datasets
```

```bash
docker compose exec postgres psql -U rag -d rag -c "SELECT status, count(*) FROM documents GROUP BY status;"
```

### 4. Вопросы
```bash
# ответ со ссылками [1], [2] и списком источников
curl -s -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What awards did ZX Bank win in 2023?"}'

# то же потоком (SSE): события token, затем sources, затем done
curl -N -X POST http://localhost:8000/ask/stream -H "Content-Type: application/json" \
  -d '{"question": "What awards did ZX Bank win in 2023?"}'

# вопрос не по документам: «Не знаю: в документах этого нет», модель не вызывается
curl -s -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What is the capital of France?"}'
```

### Остановка
```bash
docker compose down
```

## Почему очередь, а не BackgroundTasks

`BackgroundTasks` выполняется в процессе API. Если API перезапустится посреди разбора, задача пропадёт, а документ навсегда останется в статусе `pending`.

Очередь (taskiq + Redis) хранит задачу вне процесса API, поэтому перезапуск API ей не мешает.
## Chunking

Документы короткие (1–3 страницы) с чёткой структурой, поэтому режем **по структуре**:
- **PDF**: заголовки определяются по размеру шрифта (крупнее основного текста).
- **DOCX**: по стилям `Heading`; **MD**: по `#`.
- раздел длиннее 1500 символов режется рекурсивно (`\n\n` → `\n` → `. ` → пробел) с перекрытием 150 символов;
- заголовок раздела добавляется в начало текста куска: без него кусок из середины раздела теряет смысл для поиска.

Качество поиска проверено на 1070 вопросах корпуса (нужный документ в выдаче): hit@1 70%, hit@3 86%, hit@5 91%, hit@10 95%.

## Порог «не знаю»

Порог **0.55**. Подбирался на двух наборах: 1070 вопросов из CSV корпуса и 25 совсем посторонних вопросов («What is the capital of France?»).


| Порог | Вопросов корпуса получат «не знаю» зря | Посторонних дойдёт до модели |
|---|----------------------------------------|---|
| 0.50 | 0.1%                                   | 16% |
| **0.55** | **1.8%**                               | **0%** |
| 0.60 | 6.5%                                   | 0% |

## Замеры скорости

RTX 3050 Laptop 4 ГБ, Qwen3.5-2B Q4_K_M. На каждую строку 10 разных вопросов, кэш промпта выключен. TTFT: время до первого токена.

| Кусков | Токенов в промпте | TTFT (медиана) |
|---|-------------------|----------------|
| 2 | 444               | 183 мс         |
| 3 | 591               | 277 мс         |
| 5 | 869               | 360 мс         |

###### **Что ограничивает скорость: контекст читается со скоростью 3000 ток/с, ответ генерируется 104 ток/с. Время всего ответа задаёт генерация.**

## Повторить замеры

Нужно: сервис поднят (`make up`), корпус загружен, модели запущены. Корпус лежит вне репозитория: по умолчанию ищется в `../RAG-Multi-Corpus`, другой путь задаётся через `CORPUS_DIR`. Папка монтируется в контейнер только на время замера.

```bash
make tune  CORPUS_DIR=/path/to/RAG-Multi-Corpus   # порог «не знаю» (нужна bge-m3)
make eval  CORPUS_DIR=/path/to/RAG-Multi-Corpus   # hit@k (нужна bge-m3)
make bench CORPUS_DIR=/path/to/RAG-Multi-Corpus   # время до первого слова при 2, 3 и 5 кусках (нужны обе модели)
```


## Известные ограничения

- **Outbox не реализован.** Если процесс упадёт между `commit` документа и постановкой задачи в Redis, документ останется в `pending`.
