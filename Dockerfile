# Jupyter environment for the Udacity Data Science blog-post project.
# Based on a slim Python image with the data-science stack pinned in requirements.txt.
FROM python:3.12-slim

# Avoid interactive prompts and keep Python output unbuffered for clean logs.
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System packages: curl is handy for ad-hoc data downloads inside the container.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /home/jovyan/work

# Install the Python data-science stack first so the layer is cached across rebuilds.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip \
    && pip install -r /tmp/requirements.txt

EXPOSE 8888

# Launch JupyterLab with no token so the notebook is easy to open locally.
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", \
     "--allow-root", "--ServerApp.token=", "--ServerApp.password=", \
     "--ServerApp.root_dir=/home/jovyan/work"]
