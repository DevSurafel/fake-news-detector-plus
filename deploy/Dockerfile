# Training image: runs the DVC pipeline (random forest by default)
FROM python:3.11-slim

WORKDIR /home/fake-news
ENV PYTHONPATH=/home/fake-news \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt requirements-dev.txt requirements-bot.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt

COPY . .

CMD ["dvc", "repro", "train-random-forest"]
