# The images of the project. Build from the project root, after scripts.train_telco:
#
#     docker build -t cicpp-api:online .                                public server
#     docker build -t cicpp-dashboard:online --target dashboard-online .  public server
#     docker build -t cicpp-api:local --target api-local .              this computer
#
# Only the last one includes the KKBox model, if there is one. It was trained on
# competition data, so keep that image to yourself.
FROM python:3.12.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# LightGBM needs this library to use several processor cores
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Installed before the code is copied, so that a code change does not repeat it
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

# Nothing runs as root. The service only writes to the folder for monitoring.
RUN useradd --no-create-home app && install -d -o app data/monitoring


FROM base AS dashboard-online
COPY dashboard/requirements.txt dashboard/requirements.txt
RUN pip install --no-cache-dir -r dashboard/requirements.txt
COPY configs/config.yaml configs/config.yaml
COPY .streamlit/config.toml .streamlit/config.toml
COPY src src
COPY dashboard dashboard
COPY models/telco models/telco
# Made-up customers only, and no upload
ENV CICPP_ONLINE=1
USER app
EXPOSE 8501
# Hosting platforms choose the port with the variable PORT
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD \
    ["python", "-c", "import os, urllib.request as r; r.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8501') + '/_stcore/health', timeout=4)"]
CMD ["sh", "-c", "exec python -m streamlit run dashboard/app.py --server.headless true --server.fileWatcherType none --server.address 0.0.0.0 --server.port ${PORT:-8501}"]


FROM base AS api-code
COPY configs/config.yaml configs/config.yaml
COPY src src
COPY monitoring monitoring
COPY api api
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD \
    ["python", "-c", "import os, urllib.request as r; r.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/health', timeout=4)"]
# 0.0.0.0 is needed inside a container. The docker run command decides who can reach it.
CMD ["sh", "-c", "exec python -m uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]


FROM api-code AS api-local
COPY models models


# Built if no target is given, so that nobody shares the KKBox model by mistake
FROM api-code AS api-online
COPY models/telco models/telco
# Does not start without the variable CICPP_API_KEY
ENV CICPP_ONLINE=1
