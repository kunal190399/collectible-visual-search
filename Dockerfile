FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 FIELD_DEMO_DIR=/tmp/field-index-demo HF_HOME=/tmp/field-index-models
ARG REQUIREMENTS=requirements.txt
ARG PIP_DEFAULT_TIMEOUT=60
ARG PIP_FIND_LINKS
ARG PIP_NO_INDEX
COPY requirements*.txt .
RUN set -eu; \
    if [ "$REQUIREMENTS" = requirements-vit.txt ]; then \
        torch_requirement=$(grep '^torch[<>=]' "$REQUIREMENTS"); \
        pip install --no-cache-dir --no-deps \
            --index-url https://download.pytorch.org/whl/cpu "$torch_requirement"; \
    fi; \
    pip install --no-cache-dir -r "$REQUIREMENTS"
COPY retrieval.py encoder.py demo_data.py service.py searchctl.py ./
COPY ui ./ui
COPY demo ./demo
USER 10001
EXPOSE 8000
CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000"]
