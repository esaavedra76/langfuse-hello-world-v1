ARG PYTHON_IMAGE=python:3.14-slim
FROM ${PYTHON_IMAGE}

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py arithmetic.py .

EXPOSE 8002

CMD ["python", "server.py"]
