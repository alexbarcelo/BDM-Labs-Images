FROM python:3.13-slim

RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

# Download the CMU Movie Summary Corpus (CC BY-SA, ~29 MB compressed).
# Baking it into the image is a deliberate move
# (no downloads during `docker compose up` process)
RUN mkdir -p /data && \
    curl -sL "http://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz" \
    | tar -xz -C /data/

RUN pip install --no-cache-dir \
        "pymilvus==2.6.*" \
        "psycopg2-binary" \
        "boto3"

WORKDIR /app
COPY seed.py .

CMD ["python", "seed.py"]
