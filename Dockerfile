# The search page and its API in a container, on the sample data.
#
#   docker build -t searchengine-web .
#   docker run --rm -p 127.0.0.1:8000:8000 searchengine-web          # http://localhost:8000
#   docker compose --profile web up -d --wait                         # with Elasticsearch
#
# Two stages. The first builds the package's wheel; the second installs it,
# with nothing but what the server needs, and runs it as a user without
# root rights. Both start from the same Python image, pinned by digest like
# the GitHub Actions; Dependabot proposes updates.

FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS build
WORKDIR /src
# The exact versions CI uses, also for the isolated environment in which
# `python -m build` installs hatchling.
ENV PIP_CONSTRAINT=/src/requirements-dev.txt \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1
COPY requirements-dev.txt pyproject.toml README.md LICENSE ./
COPY searchengine ./searchengine
RUN python -m pip install build && python -m build --wheel --outdir /dist

FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
COPY --from=build /dist/ /tmp/dist/
COPY requirements-dev.txt /tmp/
RUN wheel="$(ls /tmp/dist/*.whl)" \
    && python -m pip install --constraint /tmp/requirements-dev.txt "${wheel}[es,web]" \
    && rm -r /tmp/dist /tmp/requirements-dev.txt \
    && useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin app
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=2)"]
# Every interface: the port is published from the container's own network.
# The server still answers only requests for localhost and 127.0.0.1;
# add --allowed-host NAME to serve it under another name.
ENTRYPOINT ["searchengine-web", "--host", "0.0.0.0"]
