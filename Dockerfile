FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml ./
COPY mofmind ./mofmind
COPY configs ./configs
COPY data/manuals ./data/manuals
RUN pip install --no-cache-dir -e .
EXPOSE 8000
CMD ["uvicorn", "mofmind.api.main:app", "--host", "0.0.0.0", "--port", "8000"]