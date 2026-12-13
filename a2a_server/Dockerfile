ARG PYTHON_IMAGE=python:3.14-slim
FROM ${PYTHON_IMAGE}

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --from=workshop model_config.py .
COPY server.py .

EXPOSE 8003

CMD ["python", "server.py"]
