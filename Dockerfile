FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt /app/
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && rm -rf /root/.cache/pip

COPY src /app/src
COPY mcl /app/mcl
COPY Ravn /app/Ravn
COPY Mendota /app/Mendota

# Default: forward run of the Ravn example. Override the command, e.g.
#   docker run lake-m3 python src/calibrate_M3_jax.py Mendota --sensitivity-only
CMD ["python", "src/run_M3_jax.py", "Ravn"]
