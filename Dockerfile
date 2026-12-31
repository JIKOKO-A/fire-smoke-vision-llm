FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --retries 10 --timeout 120 --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY pyproject.toml ./
RUN mkdir -p app \
    && printf '# build placeholder\n' > README.md \
    && pip install --no-cache-dir --retries 10 --timeout 120 ".[genai]" \
    && pip uninstall -y opencv-python fire-smoke-detection \
    && pip install --no-cache-dir --retries 10 --timeout 120 --force-reinstall --no-deps "opencv-python-headless>=4.10,<5.0"

COPY README.md ./
COPY app ./app
COPY docs ./docs
COPY scripts ./scripts

RUN pip install --no-cache-dir --no-deps --no-build-isolation . \
    && mkdir -p /app/data/uploads /app/data/evidence /app/models

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
