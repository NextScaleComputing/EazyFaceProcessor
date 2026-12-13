FROM python:3.12-slim-bookworm AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
	&& apt-get install -y --no-install-recommends build-essential \
	&& rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

FROM python:3.12-slim-bookworm AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
	PYTHONUNBUFFERED=1 \
	PYTHONDONTWRITEBYTECODE=1 \
	HOME=/home/app \
	PROCESSOR_HOST=0.0.0.0 \
	PROCESSOR_PORT=80 \
	PROCESSOR_CTX_ID=-1 \
	PROCESSOR_MODEL_PACK=buffalo_l \
	PROCESSOR_DET_SIZE=640 \
	PROCESSOR_ENABLED_MODULES=detection,recognition \
	PROCESSOR_MAX_CONCURRENCY=4 \
	PROCESSOR_REQUEST_TIMEOUT_SECONDS=30

RUN apt-get update \
	&& apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
	&& rm -rf /var/lib/apt/lists/* \
	&& groupadd --gid 10001 app \
	&& useradd --uid 10001 --gid app --create-home app \
	&& mkdir -p /home/app/.insightface \
	&& chown app:app /home/app/.insightface

COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY __init__.py app.py config.py image_processor.py liveness.py main.py observability.py quality.py schemas.py ui.py ./FaceProcessor/

USER app
EXPOSE 80
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
	CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + (os.getenv('EXTRACTOR_PORT') or os.getenv('PROCESSOR_PORT', '80')) + '/health', timeout=3)" || exit 1

CMD ["python", "-m", "FaceProcessor.main"]
