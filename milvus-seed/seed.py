"""
Seed script for the Milvus hands-on lab.

Data source: CMU Movie Summary Corpus (CC BY-SA)
  Bamman, O'Connor & Smith, ACL 2013
  http://www.cs.cmu.edu/~ark/personas/

Runs once at stack startup:
  1. Parses the CMU dataset (metadata + plot summaries + cast).
  2. Creates the PostgreSQL schema and inserts rows (idempotent).
  3. Creates the MinIO raw-docs bucket and uploads one .txt per film.
  4. Creates the empty Milvus collection with schema and HNSW index.

Safe to re-run: each step checks for existing data and skips if already done.
"""

import json
import os
import random
import re
import psycopg2
import psycopg2.extras
import boto3
from botocore.exceptions import ClientError
from collections import defaultdict
from pymilvus import (
    connections,
    utility,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
)

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_DIR      = "/data/MovieSummaries"
MINIO_ENDPOINT = os.environ["MINIO_ENDPOINT"]
MINIO_KEY      = os.environ["MINIO_ACCESS_KEY"]
MINIO_SECRET   = os.environ["MINIO_SECRET_KEY"]
RAW_BUCKET     = "raw-docs"
PG_DSN         = os.environ["PG_DSN"]
MILVUS_HOST    = os.environ["MILVUS_HOST"]
MILVUS_PORT    = int(os.environ["MILVUS_PORT"])

COLLECTION_NAME = "movie_overviews"
EMBEDDING_DIM   = 384

MAX_MOVIES      = 5_000   # cap to keep the ingestion exercise fast on CPU
OVERVIEW_CHARS  = 500     # truncate summaries to this length for cleaner embeddings
RANDOM_SEED     = 42

# ── Language name → ISO-639-1 code ────────────────────────────────────────────
LANG_MAP = {
    "English Language": "en", "French Language": "fr",
    "German Language": "de",  "Spanish Language": "es",
    "Italian Language": "it", "Japanese Language": "ja",
    "Korean Language": "ko",  "Chinese Language": "zh",
    "Hindi Language": "hi",   "Russian Language": "ru",
    "Portuguese Language": "pt", "Dutch Language": "nl",
    "Swedish Language": "sv", "Danish Language": "da",
    "Norwegian Language": "no",
}


def _first_sentences(text: str, n: int = 4) -> str:
    """Return the first n sentences of text, truncating to OVERVIEW_CHARS."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    snippet = " ".join(sentences[:n])
    if len(snippet) > OVERVIEW_CHARS:
        snippet = snippet[:OVERVIEW_CHARS].rsplit(" ", 1)[0] + "…"
    return snippet


# ── Load dataset ──────────────────────────────────────────────────────────────

def load_summaries() -> dict[str, str]:
    summaries: dict[str, str] = {}
    with open(f"{DATA_DIR}/plot_summaries.txt", encoding="utf-8") as f:
        for line in f:
            parts = line.split("\t", 1)
            if len(parts) == 2:
                summaries[parts[0]] = parts[1].strip()
    return summaries


def load_cast() -> dict[str, list[str]]:
    """Return {wiki_id: [actor_name, ...]} keeping the first 5 actors per film."""
    cast: dict[str, list[str]] = defaultdict(list)
    with open(f"{DATA_DIR}/character.metadata.tsv", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 9:
                wiki_id    = parts[0]
                actor_name = parts[8].strip()
                if actor_name and len(cast[wiki_id]) < 5:
                    cast[wiki_id].append(actor_name)
    return cast


def load_movies(max_movies: int = MAX_MOVIES) -> list[dict]:
    print("  Loading CMU plot summaries…")
    summaries = load_summaries()
    print(f"    {len(summaries):,} summaries loaded.")

    print("  Loading cast metadata…")
    cast_map = load_cast()

    rng = random.Random(RANDOM_SEED)

    movies = []
    with open(f"{DATA_DIR}/movie.metadata.tsv", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 9:
                continue

            wiki_id = parts[0]
            if wiki_id not in summaries:
                continue

            raw_summary = summaries[wiki_id]
            if len(raw_summary) < 100:
                continue

            # Release year
            date = parts[3]
            if not date or len(date) < 4:
                continue
            try:
                year = int(date[:4])
            except ValueError:
                continue
            if year < 1950:
                continue

            # Language — keep English and unknowns; skip clearly non-English
            try:
                langs = json.loads(parts[6]) if parts[6] else {}
            except (json.JSONDecodeError, ValueError):
                langs = {}
            lang_names = list(langs.values())
            is_english = (
                not lang_names
                or any("English" in l for l in lang_names)
            )
            if not is_english:
                continue

            lang_code = "en"
            for name in lang_names:
                if name in LANG_MAP:
                    lang_code = LANG_MAP[name]
                    break

            # Genres
            try:
                genre_dict = json.loads(parts[8]) if parts[8] else {}
            except (json.JSONDecodeError, ValueError):
                genre_dict = {}
            genres = list(genre_dict.values())
            if not genres:
                genres = ["Unknown"]

            # Runtime
            try:
                runtime = int(float(parts[5])) if parts[5] else None
            except ValueError:
                runtime = None

            # Box office
            try:
                box_office = int(float(parts[4])) if parts[4] else 0
            except ValueError:
                box_office = 0

            # Synthetic vote data (CMU has no ratings — seeded for reproducibility)
            vote_average = round(rng.gauss(6.5, 1.2), 1)
            vote_average = max(1.0, min(9.9, vote_average))
            vote_count   = rng.randint(50, 15_000)

            overview = _first_sentences(raw_summary)

            movies.append({
                "id":           int(wiki_id),
                "title":        parts[2].strip(),
                "release_year": year,
                "genres":       genres,
                "cast_members": cast_map.get(wiki_id, []),
                "runtime_min":  runtime,
                "vote_average": vote_average,
                "vote_count":   vote_count,
                "box_office":   box_office,
                "language":     lang_code,
                "overview":     overview,
            })

    print(f"  {len(movies):,} usable English films found (1950+, has summary).")

    if len(movies) > max_movies:
        rng.shuffle(movies)
        movies = movies[:max_movies]
        print(f"  Sampled down to {max_movies:,}.")

    return movies


# ── PostgreSQL ────────────────────────────────────────────────────────────────

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS movies (
    id            BIGINT PRIMARY KEY,
    title         TEXT NOT NULL,
    release_year  SMALLINT,
    genres        TEXT[],
    cast_members  TEXT[],
    runtime_min   SMALLINT,
    vote_average  NUMERIC(3,1),
    vote_count    INTEGER,
    box_office    BIGINT,
    language      CHAR(2),
    overview      TEXT
);
"""


def seed_postgres(movies: list[dict]) -> None:
    conn = psycopg2.connect(PG_DSN)
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(CREATE_TABLE)
        cur.execute("SELECT COUNT(*) FROM movies")
        if cur.fetchone()[0] > 0:
            print(f"  PostgreSQL: already populated, skipping.")
            conn.close()
            return

        rows = [
            (
                m["id"], m["title"], m["release_year"], m["genres"],
                m["cast_members"], m["runtime_min"], m["vote_average"],
                m["vote_count"], m["box_office"], m["language"], m["overview"],
            )
            for m in movies
        ]
        psycopg2.extras.execute_values(
            cur,
            """
            INSERT INTO movies
                (id, title, release_year, genres, cast_members, runtime_min,
                 vote_average, vote_count, box_office, language, overview)
            VALUES %s
            """,
            rows,
            page_size=500,
        )
        print(f"  PostgreSQL: inserted {len(rows):,} rows.")
    conn.close()


# ── MinIO ─────────────────────────────────────────────────────────────────────

def seed_minio(movies: list[dict]) -> None:
    s3 = boto3.client(
        "s3",
        endpoint_url=MINIO_ENDPOINT,
        aws_access_key_id=MINIO_KEY,
        aws_secret_access_key=MINIO_SECRET,
    )

    try:
        s3.head_bucket(Bucket=RAW_BUCKET)
    except ClientError:
        s3.create_bucket(Bucket=RAW_BUCKET)
        print(f"  MinIO: created bucket '{RAW_BUCKET}'.")

    resp = s3.list_objects_v2(Bucket=RAW_BUCKET, MaxKeys=1)
    if resp.get("KeyCount", 0) > 0:
        print(f"  MinIO: bucket already contains objects, skipping upload.")
        return

    for m in movies:
        s3.put_object(
            Bucket=RAW_BUCKET,
            Key=f"{m['id']}.txt",
            Body=m["overview"].encode(),
            ContentType="text/plain",
        )
    print(f"  MinIO: uploaded {len(movies):,} overview files.")


# ── Milvus ────────────────────────────────────────────────────────────────────

def create_milvus_collection() -> None:
    connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)

    if utility.has_collection(COLLECTION_NAME):
        print(f"  Milvus: collection '{COLLECTION_NAME}' already exists, skipping.")
        return

    fields = [
        FieldSchema("movie_id",     DataType.INT64,        is_primary=True, auto_id=False),
        FieldSchema("release_year", DataType.INT32),
        FieldSchema("vote_average", DataType.FLOAT),
        FieldSchema("embedding",    DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
    ]
    schema = CollectionSchema(fields, description="Movie overview embeddings — CMU Movie Summary Corpus")
    col    = Collection(COLLECTION_NAME, schema)
    col.create_index(
        field_name="embedding",
        index_params={
            "index_type": "HNSW",
            "metric_type": "COSINE",
            "params": {"M": 16, "efConstruction": 256},
        },
    )
    print(f"  Milvus: created collection '{COLLECTION_NAME}' with HNSW/COSINE index.")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading CMU Movie Summary Corpus…")
    movies = load_movies()

    print(f"\nSeeding PostgreSQL…")
    seed_postgres(movies)

    print(f"\nSeeding MinIO…")
    seed_minio(movies)

    print(f"\nCreating Milvus collection…")
    create_milvus_collection()

    print("\nDone. Stack is ready.")
