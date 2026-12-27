# The prediction service with the trained models inside.
# Build from the project root, after scripts.train_telco:
#     docker build -t cicpp-api .
# If there is a KKBox model, it is included. It was trained on competition data, so
# keep such an image to yourself.
FROM python:3.12.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# LightGBM needs this library to use several processor cores
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Installed before the code is copied, so that a code change does not repeat it
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

COPY configs/config.yaml configs/config.yaml
COPY src src
COPY monitoring monitoring
COPY api api
COPY models models

# The service does not run as root. It only writes to the folder for monitoring.
RUN useradd --no-create-home app && install -d -o app data/monitoring
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD \
    ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# 0.0.0.0 is needed inside a container. The docker run command decides who can reach it.
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
