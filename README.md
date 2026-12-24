# Fake News Detector Plus

**An end-to-end machine learning system that classifies short political statements as likely real or fake, served through a REST API, a Chrome extension and a Telegram bot.**

[![CI](https://github.com/DevSurafel/fake-news-detector-plus/actions/workflows/ci.yml/badge.svg)](https://github.com/DevSurafel/fake-news-detector-plus/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Lightning%202-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-pipeline-945DD6?logo=dvc&logoColor=white)
![Telegram](https://img.shields.io/badge/Telegram-bot-26A5E4?logo=telegram&logoColor=white)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)

![Chrome extension demo](assets/shorter_live_run.gif)

> This project is based on [**mihail911/fake-news**](https://github.com/mihail911/fake-news) by Mihail Eric. See [Acknowledgements](#acknowledgements) and [What's new in this version](#whats-new-in-this-version).

---

## Overview

The detector is trained on the [LIAR-PLUS](https://github.com/Tariq60/LIAR-PLUS) dataset of fact-checked US political statements. The six PolitiFact labels are collapsed into a binary task (`pants-fire`, `false`, `barely-true` → fake; `half-true`, `mostly-true`, `true` → real).

Two models are available:

| Model | Features | Config |
|---|---|---|
| Random forest (default, served by the API) | TF-IDF n-grams + speaker metadata + binned credit-history counts | `config/random_forest.json` |
| RoBERTa (fine-tuned `roberta-base`) | Statement text only | `config/roberta.json` |

The trained random forest is exposed through a FastAPI service, which the Chrome extension and the Telegram bot both call.

## Features

- **Reproducible pipeline** with [DVC](https://dvc.org/): clean data → compute credit bins → train
- **Random forest** baseline with scikit-learn feature unions
- **RoBERTa** classifier with Hugging Face Transformers and PyTorch Lightning 2 (runs on CPU or GPU)
- **Experiment tracking** with MLflow (params and val/test metrics per run)
- **REST API** with input validation, batch predictions, `/health` and configurable CORS
- **Telegram bot** that checks any message you send it
- **Chrome extension** that labels highlighted text on any web page
- **Tests** with pytest (features, models, API, bot) and a Great Expectations data suite
- **Docker images** for training and serving, plus **GitHub Actions CI**

## What's new in this version

Changes made on top of the original project:

- **Ported to current libraries**: pydantic 2 / pydantic-settings, scikit-learn 1.x (`get_feature_names_out`), PyTorch Lightning 2 (`on_validation_epoch_end`, `accelerator="auto"`), Python 3.11 to 3.13. The old pins (including the broken `sklearn==0.0` package) no longer install.
- **Bug fixes**
  - `normalize_labels` lower-cased the dictionary key instead of the label value, so labels like `"TRUE "` crashed.
  - Free-text API requests have no speaker metadata; those `None` values became NaN in the `DictVectorizer` and the random forest rejected them. Missing metadata is now encoded as an empty category.
  - Empty credit-history cells crashed `float()`; they are now NaN, ignored when computing bins and mapped to an "unknown" bin.
  - RoBERTa `predict` hard-coded `.cuda()` and crashed on CPU machines; it now uses the available device and returns softmax probabilities (it returned raw logits).
  - RoBERTa evaluation loaded a hard-coded checkpoint file name; it now picks the best checkpoint in the output folder (or `checkpoint_path` from the config).
- **API**: `/health`, `/api/predict-fakeness/batch` (up to 32 statements), `verdict` and `confidence` in responses, empty/oversized input rejected with 422, a clear 503 when no model is loaded, CORS origins from `ALLOWED_ORIGINS` (credentials are no longer combined with a wildcard origin).
- **Telegram bot** (`fake_news/bot/telegram_bot.py`) built on python-telegram-bot 21+.
- **Training CLI**: `--evaluate` flag, torch only imported for RoBERTa, scripts runnable without setting `PYTHONPATH`.
- **Chrome extension**: ignores accidental clicks and very short selections, handles API errors, shows the model's confidence, builds the popup with DOM APIs instead of `innerHTML`.
- **Ops**: Dockerfiles on `python:3.11-slim` (non-root serving image with a healthcheck), a GitHub Actions workflow, split requirement files, `.env.example`.
- **Tests**: from 9 to 29 tests, covering the fixes above, model save/reload, metrics, every API endpoint and the bot helpers.

## How it works

```mermaid
flowchart LR
    A[data/raw/*.tsv<br/>LIAR-PLUS] -->|normalize_and_clean_data.py| B[data/processed/<br/>cleaned_*.json]
    B -->|compute_credit_bins.py| C[optimal_credit_bins.json]
    B --> D[fake_news/train.py]
    C --> D
    D -->|random forest| E[model_checkpoints/random_forest]
    D -->|RoBERTa| F[model_checkpoints/roberta]
    D -.metrics.-> M[(MLflow)]
    E --> S[FastAPI server]
    S <--> X[Chrome extension]
    S <--> T[Telegram bot]
    S <--> U[curl / other clients]
```

The random forest featurizer is a scikit-learn `FeatureUnion` of:

1. **TF-IDF** over the statement text.
2. **Manual features** through a `DictVectorizer`: speaker, speaker title, state, party affiliation (all normalized to canonical forms), and the speaker's five credit-history counts bucketed into 10 histogram bins learned on the training set.

## Tech stack

Python, scikit-learn, PyTorch, Hugging Face Transformers, PyTorch Lightning, DVC, MLflow, FastAPI, Uvicorn, pydantic, python-telegram-bot, httpx, pytest, Great Expectations, Docker, GitHub Actions, Chrome Extensions (Manifest V2).

## Setup

```bash
git clone https://github.com/DevSurafel/fake-news-detector-plus.git
cd fake-news-detector-plus
python -m venv .venv && source .venv/bin/activate

pip install -r requirements.txt          # pipeline, random forest, API
pip install -r requirements-bot.txt      # Telegram bot (optional)
pip install -r requirements-roberta.txt  # RoBERTa (optional, installs torch)
pip install -r requirements-dev.txt      # tests, DVC, notebooks (optional)

cp .env.example .env                     # then fill in the values
```

Download `train2.tsv`, `val2.tsv` and `test2.tsv` from [LIAR-PLUS](https://github.com/Tariq60/LIAR-PLUS/tree/master/dataset/tsv) into `data/raw/`.

### Environment variables

| Variable | Used by | Default | Description |
|---|---|---|---|
| `MODEL_DIR` | API | `model_checkpoints/random_forest` | Folder with `model.pkl` and `featurizer.pkl` |
| `ALLOWED_ORIGINS` | API | `*` | Comma-separated CORS origins |
| `MAX_STATEMENT_LENGTH` | API | `2000` | Longest accepted statement (characters) |
| `MLFLOW_TRACKING_URI` | training | MLflow default (`sqlite:///mlflow.db`) | Where runs are logged |
| `TELEGRAM_BOT_TOKEN` | bot | none | Token from [@BotFather](https://t.me/BotFather) |
| `FAKE_NEWS_API_URL` | bot | `http://127.0.0.1:8000` | Base URL of the API |

## Usage

### Train

```bash
dvc repro train-random-forest     # runs cleaning, credit bins and training
dvc repro train-roberta           # needs requirements-roberta.txt
```

Or step by step:

```bash
python scripts/normalize_and_clean_data.py --train-data-path data/raw/train2.tsv \
  --val-data-path data/raw/val2.tsv --test-data-path data/raw/test2.tsv --output-dir data/processed
python scripts/compute_credit_bins.py --train-data-path data/processed/cleaned_train_data.json \
  --output-path data/processed/optimal_credit_bins.json
python fake_news/train.py --config-file config/random_forest.json

# Re-evaluate a saved model without retraining
python fake_news/train.py --config-file config/random_forest.json --evaluate
```

Validation and test metrics (accuracy, F1, AUC, confusion matrix) are logged to the console and to MLflow (`mlflow ui`).

### Serve the API

```bash
uvicorn fake_news.server.main:app --host 0.0.0.0 --port 8000
```

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok","model_loaded":true}

curl -X POST http://127.0.0.1:8000/api/predict-fakeness \
  -H "Content-Type: application/json" \
  -d '{"text": "The unemployment rate fell last year."}'
# {"label":1,"probs":[0.36,0.64],"verdict":"real","confidence":0.64}

curl -X POST http://127.0.0.1:8000/api/predict-fakeness/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": [{"text": "first statement"}, {"text": "second statement"}]}'
```

`label` is `1` for real and `0` for fake, and `probs` is `[P(fake), P(real)]`. The values above only show the response format. Interactive docs are at `http://127.0.0.1:8000/docs`.

### Telegram bot

With the API running and `TELEGRAM_BOT_TOKEN` set:

```bash
python -m fake_news.bot.telegram_bot
```

Send the bot any statement, or use `/check <statement>`, `/start` and `/help`.

### Chrome extension

1. Start the API on `127.0.0.1:8000`.
2. Open `chrome://extensions`, enable **Developer mode**, click **Load unpacked** and select `deploy/extension/`.
3. Highlight a sentence on any page to see a REAL or FAKE tag with the confidence.

### Docker

```bash
# Serving image (train first so model_checkpoints/random_forest exists)
docker build -f deploy/Dockerfile.serve -t fake-news-api .
docker run -p 8000:8000 fake-news-api

# Training image
docker build -f deploy/Dockerfile -t fake-news-train .
```

## Project structure

```
.
├── config/                    # model configs (random_forest.json, roberta.json)
├── data/raw, data/processed/  # DVC-tracked data (not committed)
├── deploy/
│   ├── Dockerfile             # training image
│   ├── Dockerfile.serve       # API image
│   └── extension/             # Chrome extension
├── fake_news/
│   ├── bot/telegram_bot.py    # Telegram bot client
│   ├── model/                 # base interface + metrics, random forest, RoBERTa
│   ├── server/main.py         # FastAPI app
│   ├── utils/                 # Datapoint schema, features, constants, readers
│   └── train.py               # training / evaluation entry point
├── notebooks/                 # exploratory data analysis and error analysis
├── scripts/                   # data cleaning and credit-bin computation
├── tests/                     # pytest suite + Great Expectations suite
├── dvc.yaml / dvc.lock        # pipeline definition
└── requirements*.txt
```

## Tests

```bash
pip install -r requirements.txt -r requirements-bot.txt pytest
python -m pytest tests -q
```

The suite (29 tests) runs without downloading any data or model. The Great Expectations data checks in `tests/great_expectations/validate_data.py` use the legacy (v2 batch) API of `great_expectations` 0.13 from the original project and need that version and the processed data.

## Roadmap

- Serve the RoBERTa model behind the same API with a model switch
- Explain predictions (top TF-IDF terms or SHAP values) in API responses
- Migrate the Chrome extension to Manifest V3

## Acknowledgements

- This repository is based on [**mihail911/fake-news**](https://github.com/mihail911/fake-news) by **Mihail Eric**, which accompanies his blog series on building an ML application from idea to deployment ([setup](https://www.mihaileric.com/posts/setting-up-a-machine-learning-project/), [EDA](https://www.mihaileric.com/posts/performing-exploratory-data-analysis/), [model v1](https://www.mihaileric.com/posts/machine-learning-project-model-v1/), [error analysis and model v2](https://www.mihaileric.com/posts/machine-learning-project-error-analysis-model-v2/), [deployment](https://www.mihaileric.com/posts/machine-learning-project-model-deployment/)). The pipeline design, models, notebooks, Chrome extension, demo GIF and data suite come from that project.
- Dataset: [LIAR-PLUS](https://github.com/Tariq60/LIAR-PLUS) (Alhindi et al., 2018), built on the LIAR dataset (Wang, 2017).

## License

Licensed under the **GNU Affero General Public License v3.0**, the license of the original project. See [LICENSE](LICENSE). Modifications in this repository are released under the same license.

The model only reflects patterns in fact-checked US political statements. Use it as a hint, not as a fact check.

## Author

**Surafel Diriba**: [GitHub](https://github.com/DevSurafel) · [Portfolio](https://devsurafel.github.io/?utm_source=fake-news-detector-plus)
