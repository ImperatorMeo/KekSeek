# Гибридный семантический поиск и ранжирование мемов (SigLIP 2 + RapidOCR + E5 + BM25 + k-NN)

Учебный проект по курсу **«Основы машинного обучения»**: двуязычный (RU + EN) поиск мемов по текстовому запросу и изображению с интеграцией в Telegram-бота.

## Архитектура системы

1. **Визуальный энкодер (`SigLIP 2`)**: `google/siglip2-base-patch16-224` строит L2-нормализованные векторы (768-d) и калиброванные вероятности релевантности (`sigmoid(cos * logit_scale + logit_bias)`).
2. **Двухслойная OCR-ветка**:
   - **Слой 1 (Распознавание и семантика)**: `RapidOCR` (`PP-OCRv5 Cyrillic`, читает кириллицу, латиницу, Impact-шрифт и курсив с фильтрацией UI-шума) → текстовый эмбеддер `intfloat/multilingual-e5-small` (384-d) для поиска по смыслу подписи.
   - **Слой 2 (Лексический)**: `BM25Okapi` (`rank-bm25`) + поиск подстрок внутри склеенных OCR-токенов.
3. **Динамическое ранжирование (`k-NN` + Hybrid Fusion)**:
   - Точный косинусный `k-NN` (`sklearn.neighbors.NearestNeighbors(metric="cosine")`) по визуальным и OCR-векторам.
   - Пороговая отсечка (`min_visual_prob`, `min_ocr_sim` / `z_ocr`, `min_final_score`, `min_relative_ratio`): бот возвращает **только реально подходящие** мемы (до 60 штук), не «додумывая» слабый хвост.
4. **Telegram-бот (`aiogram 3`)**:
   - Поиск по тексту с перелистыванием (`<` / `>`) и просмотром скоров (`📊 Скоры / OCR`).
   - Поиск похожих мемов (`🔎 Похожие`) через Image-to-Image `k-NN`.
   - Загрузка новых мемов в базу прямо из чата с дедупликацией по SHA-256.
   - Случайный мем (`/random` или кнопка `🎲 Случайный мем`) с переходом к поиску похожих.

## Быстрый старт

### 1. Установка зависимостей
```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Индексация датасетов
- **Вариант А (Быстро, на бесплатном GPU T4)**: откройте `notebooks/colab_batch_index.ipynb` в Kaggle или Google Colab, подключите датасеты (*Memes in Russian Picture Dataset*, *Ultimate Reddit Meme Dataset* и др.), получите `meme_bundle.zip` и распакуйте в `data/`.
- **Вариант Б (Локальная папка со своими мемами)**:
  ```powershell
  .\.venv\Scripts\python.exe -m scripts.build_index --input-dir data\raw\my_memes --source personal
  ```
- **Очистка визуальных дубликатов (опционально)**:
  ```powershell
  .\.venv\Scripts\python.exe -m scripts.deduplicate_index --apply
  ```

### 3. Оценка качества (для отчёта по МО)
```powershell
# Создать шаблон из 30 случайных мемов для ручной разметки запросов
.\.venv\Scripts\python.exe -m scripts.evaluate --create-template --sample-size 30

# Запустить сравнение Recall@1, Recall@5, Recall@10, MRR, NDCG@10
.\.venv\Scripts\python.exe -m scripts.evaluate

# Построить 2D UMAP-карту эмбеддингов для презентации
.\.venv\Scripts\python.exe -m scripts.visualize_umap
```

### 4. Запуск Telegram-бота
Скопируйте `.env.example` в `.env`, вставьте `BOT_TOKEN` от `@BotFather` и запустите:
```powershell
.\.venv\Scripts\python.exe -m src.bot.main
```
