FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md gateway.example.yaml ./
COPY src/ ./src/
RUN pip install --no-cache-dir -e .
ENTRYPOINT ["gateway"]
CMD ["concurrency"]
