# Deploying the project

There are two ways. To show the project to others, the dashboard on Streamlit Community
Cloud is enough. Docker is for running the prediction service, or for another platform.

## The dashboard on Streamlit Community Cloud

This is free and runs directly from the GitHub repository, which can stay private.
Streamlit starts [`online/streamlit_app.py`](../online/streamlit_app.py) and installs the
packages in [`online/requirements.txt`](../online/requirements.txt).

**What visitors see:** the real Telco model with 500 made-up customers. There is no
upload, so that nobody sends real customer data to a public page. No dataset is in the
repository, and nothing of KKBox except its description and total results.

To try exactly this version on your own computer:

```powershell
python -m streamlit run online/streamlit_app.py --server.address 127.0.0.1
```

To put it online:

1. Open <https://share.streamlit.io> and sign in with the GitHub account that owns the
   repository. For a private repository, also allow access to private repositories.
2. Choose **Create app**, then **Yup, I have an app**.
3. Fill in the repository, the branch `main` and the file path
   `online/streamlit_app.py`. Choose a name for the address under **App URL**.
4. Under **Advanced settings**, choose Python **3.12**. No secrets are needed.
5. Choose **Deploy** and wait a few minutes.
6. An app from a private repository is private at first. To let everyone open it, choose
   **Share** and then **Make this app public**. The code stays private.

Good to know:

- **It sleeps** after 12 hours without visitors. The next visitor wakes it up with a
  button and waits a moment. Open it yourself before you show it to someone.
- **It updates itself** after each push to `main`.
- **Only one app** from a private repository can be private at a time.
- **To show a new model**, train it, add it with `git add -f models/telco/v2`, commit and
  push. The app uses the newest version. **Never add a KKBox model.**

Streamlit describes the rules for
[deploying](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy),
[sharing](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app) and
[limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app).

## Docker images

The images contain the code, the packages and the trained models. They contain no
datasets.

| Image | Option for `docker build` | Contents | Key needed |
| --- | --- | --- | --- |
| Service, online | none | Telco model | yes |
| Dashboard, online | `--target dashboard-online` | Telco model, made-up customers | no |
| Service, your computer | `--target api-local` | Telco and KKBox models | no |

**Keep the last one to yourself.** The KKBox model was trained on competition data. That
is why it is only included if you ask for it.

### On your computer

You need Docker Desktop. The Telco model is part of the repository, the KKBox model is
optional. Run all commands from the project root, with the virtual environment active:

```powershell
docker build -t cicpp-api:v1 --target api-local .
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

### Release a new model

1. Train it: `python -m scripts.train_telco`. This saves a new version, such as `v2`.
2. Build the image again as above, with that version as its tag, such as `cicpp-api:v2`.
3. Replace the running container with one from the new image.

If something is wrong with the new model, start the old image again. It still contains
the old model and the old code.

## Docker images on a public server

The online images need only what is inside them. **No dataset is uploaded.** They run on
any platform for Docker images. The dashboard shows made-up customers and has no upload,
so that nobody sends real customer data to a public page.

### 1. Build and try them

Create a key for the service. This command does not show it:

```powershell
$env:CICPP_API_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"
```

```powershell
docker build -t cicpp-api:online .
```

```powershell
docker build -t cicpp-dashboard:online --target dashboard-online .
```

```powershell
docker run -d --name cicpp-api-online -e CICPP_API_KEY -p 127.0.0.1:8010:8000 cicpp-api:online
```

```powershell
docker run -d --name cicpp-dashboard-online -p 127.0.0.1:8511:8501 cicpp-dashboard:online
```

Open <http://127.0.0.1:8511> for the dashboard. This asks the service for its model:

```powershell
Invoke-RestMethod http://127.0.0.1:8010/model -Headers @{ "X-API-Key" = $env:CICPP_API_KEY }
```

Without the key, the answer is error 401. Without the variable, the service does not
start. Remove both containers with
`docker rm -f cicpp-api-online cicpp-dashboard-online`.

### 2. Put them online

1. Create an account at a registry for images, such as Docker Hub, and a **private**
   repository in it. Sign in with `docker login`.
2. Upload an image, with your own names:

   ```powershell
   docker tag cicpp-dashboard:online <account>/<repository>:dashboard-v1
   ```

   ```powershell
   docker push <account>/<repository>:dashboard-v1
   ```

3. Create a web service from this image at a hosting platform. On Render, choose
   [Existing Image](https://render.com/docs/deploying-an-image) and add an access token
   of the registry, because the repository is private.
4. Only for the service: add the secret variable `CICPP_API_KEY`, and `/health` as the
   path for health checks.

The images listen on the port in the variable `PORT`, which such platforms set. Always
use the address with `https://`, so that nobody can read the key on the way.

### What to expect

Measured on this project's computer, with the memory and processor limited as shown:

| | Service | Dashboard |
| --- | --- | --- |
| Highest memory | 182 MB | 190 MB |
| Start with 0.1 core | 52 s | 34 s, and 51 s for the first page |
| Answer with 0.1 core | 0.9 s for one customer | 1 to 4 s for the next pages |
| Answer with 1 core | 0.08 s for one customer | |

So 512 MB of memory is enough for each of them. A free plan with a fraction of a core
works for a demo, but the first visitor after a break waits for more than a minute.

With one core, the service handles about 13 single predictions per second one after
another, but only 5 per second if eight arrive at the same time. For many customers, use
`/predict/batch`, which handles more than 1,000 customers per second.

### Before real customers use it

- **One key is shared by all callers.** To tell callers apart or to limit how often they
  call, put an API gateway in front of the service.
- **The service stores its predictions with the customer data** inside the container. They
  are lost when it restarts. To keep them, give it a protected folder, as shown in
  [Monitoring](monitoring.md). Check which privacy rules apply to this data.
- **Train with your own data first.** The model only knows the customers in the public
  Telco dataset.
