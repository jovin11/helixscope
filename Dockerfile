FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# The build mount keeps the checkout out of the installed serving image.
RUN --mount=type=bind,target=/src,rw --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -c /src/constraints/baseline-cpu.txt "/src[ml,server]"

WORKDIR /srv
EXPOSE 5001
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5001/health')"

CMD ["gunicorn", "--bind", "0.0.0.0:5001", "--workers", "1", "--threads", "4", "app:app"]
