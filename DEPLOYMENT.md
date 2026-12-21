# Deployment

## Push to GitHub
Create an empty repository on github.com, then run in the project folder:
```
printf '__pycache__/\n.venv/\n.env\n.streamlit/secrets.toml\n*.pt\n*.mp4\n' > .gitignore
git init
git add .
git commit -m "People counter"
git branch -M main
git remote add origin https://github.com/YOUR_USER/YOUR_REPO.git
git push -u origin main
```
Do not commit credentials, tokens, private videos or large weights (official weights download automatically). Check that `.streamlit/config.toml` was pushed.

## Streamlit Community Cloud (free)
1. Sign in at https://share.streamlit.io with GitHub.
2. Create app, then "Deploy a public app from GitHub".
3. Choose your repository, branch `main`, main file `app.py`. In Advanced settings pick Python 3.11.
4. Deploy. When the build finishes, copy the `*.streamlit.app` URL.
5. Open it in a private window and run one clip to confirm it is public and working.

## Hugging Face Spaces (not free for this app)
The Streamlit SDK is no longer offered, and creating a Docker Space needs a paid plan (PRO, Team or Enterprise). If you have one:
1. New Space, SDK Docker, hardware CPU basic.
2. Upload `app.py`, `counting.py`, `requirements.txt`, `packages.txt`, `.streamlit/config.toml`, `README.md` and this `Dockerfile`:
```
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN apt-get update && xargs apt-get install -y < packages.txt
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd -m -u 1000 user && chown -R user /app
USER user
CMD ["streamlit","run","app.py","--server.port=7860","--server.address=0.0.0.0"]
```
3. Put this front matter at the very top of `README.md`:
```
---
title: People Counter
sdk: docker
app_port: 7860
---
```
