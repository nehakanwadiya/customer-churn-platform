# Deploying the prediction service

The Docker image contains the code, the packages and the trained models. It contains no
datasets.

**Keep an image with the KKBox model to yourself.** The model was trained on competition
data. To build an image that you can share, move `models/kkbox` out of the project first.
The service then works for Telco only.

## Build and run

You need Docker Desktop and a trained Telco model (`python -m scripts.train_telco`). The
KKBox model is optional. Run these commands from the project root:

```powershell
docker build -t cicpp-api:v1 .
```

```powershell
docker run -d --name cicpp-api --read-only --cap-drop ALL -p 127.0.0.1:8000:8000 cicpp-api:v1
```

To keep the Telco predictions for monitoring, add a folder for them, as shown in
[Monitoring](monitoring.md). Without it, the service still answers, but its log shows an
error for every prediction that it could not store.

Open <http://127.0.0.1:8000/docs> to try it out. `docker ps` shows `healthy` once the
service is ready, and `docker logs cicpp-api` shows its log. To stop and remove it:

```powershell
docker rm -f cicpp-api
```

`127.0.0.1:` makes the service reachable from your own computer only. `--read-only` and
`--cap-drop ALL` take away rights that it does not need.

## Release a new model

1. Train it: `python -m scripts.train_telco`. This saves a new version, such as `v2`.
2. Build the image with that version as its tag: `docker build -t cicpp-api:v2 .`
3. Replace the running container with one from the new image.

If something is wrong with the new model, start the old image again. It still contains
the old model and the old code.

## Put it on a server

The image runs on any platform for Docker containers. Before other people can reach it:

- **Add a login.** The service has none. Put it behind an API gateway or a reverse proxy
  that checks who is calling and uses HTTPS.
- **Use a private image registry**, unless you want to share the model with everyone.
- **Check `/health`** from the platform, so that it restarts the service when needed.
- **Start more containers for more traffic.** One container handles about 15 single
  predictions per second, or more than 1,000 customers per second in batches.
