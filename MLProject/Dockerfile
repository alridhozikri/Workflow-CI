FROM python:3.12.7-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir mlflow scikit-learn pandas
CMD ["python", "modelling.py"]