FROM quay.io/jupyter/base-notebook:python-3.13

USER root
RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends curl && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

USER ${NB_UID}

# ── Python packages ────────────────────────────────────────────────────────────
# pymilvus            – Milvus Python client (collection management + search)
# sentence-transformers – text embedding models (all-MiniLM-L6-v2)
# psycopg2-binary     – PostgreSQL adapter
# boto3               – S3/MinIO client
# pandas              – DataFrames for result display
# umap-learn          – UMAP dimensionality reduction (bonus visualisation)
# matplotlib          – plotting (UMAP scatter)
RUN pip install --no-cache-dir \
        "pymilvus==2.6.*" \
        "sentence-transformers" \
        "psycopg2-binary" \
        "boto3" \
        "pandas" \
        "umap-learn" \
        "matplotlib"

# Pre-download the embedding model so students don't wait at runtime.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

WORKDIR /home/jovyan/work
