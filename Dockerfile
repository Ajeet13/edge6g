# CPU-only image: enough to reproduce every estimator number without a GPU.
# GPU users should install locally; shipping the CUDA runtime here would add
# ~3 GB to an image whose whole point is being reproducible and small.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m pip install --upgrade pip \
 && python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4" \
 && python -m pip install .

RUN useradd --create-home --uid 10001 edge6g
USER edge6g

WORKDIR /home/edge6g
ENTRYPOINT ["edge6g"]
CMD ["doctor"]
