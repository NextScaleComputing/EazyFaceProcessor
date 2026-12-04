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
	EXTRACTOR_HOST=0.0.0.0 \
	EXTRACTOR_PORT=80 \
	EXTRACTOR_CTX_ID=-1

RUN apt-get update \
	&& apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
	&& rm -rf /var/lib/apt/lists/* \
	&& groupadd --gid 10001 app \
	&& useradd --uid 10001 --gid app --create-home app \
	&& mkdir -p /home/app/.insightface \
	&& chown app:app /home/app/.insightface

COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY __init__.py app.py image_processor.py main.py schemas.py ./EazyFaceExtractor/

USER app
EXPOSE 80
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
	CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('EXTRACTOR_PORT', '80') + '/health', timeout=3)" || exit 1

CMD ["python", "-m", "EazyFaceExtractor.main"]

