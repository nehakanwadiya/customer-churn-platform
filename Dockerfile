# The prediction service with the trained model inside.
# Build from the project root, after scripts.train_telco:
#     docker build -t cicpp-api .
FROM python:3.12.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Installed before the code is copied, so that a code change does not repeat it
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

COPY configs/config.yaml configs/config.yaml
COPY src src
COPY api api
COPY models/telco models/telco

# The service only needs to read files, so it does not run as root
RUN useradd --no-create-home app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD \
    ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# 0.0.0.0 is needed inside a container. The docker run command decides who can reach it.
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
