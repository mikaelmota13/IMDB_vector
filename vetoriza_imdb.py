import csv
import os
import time
import traceback
from pathlib import Path
from typing import Any, Iterable

import psycopg2
from psycopg2 import sql
from psycopg2.extras import RealDictCursor, execute_values
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer
import torch

try:
    from huggingface_hub import login
except Exception: 
    login = None



DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": os.getenv("DB_PORT", "5432"),
    "dbname": os.getenv("DB_NAME", "imdb"),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD", "postgres"),
}

MODEL_LABEL = os.getenv("MODEL_LABEL", "gemma")
MODEL_NAME = os.getenv("MODEL_NAME", "google/embeddinggemma-300m")

HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")

BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
DEVICE = os.getenv("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")

# Se TABLES estiver vazio, o script descobre automaticamente todas as tabelas do schema public.
# Exemplo: TABLES="title,keyword,movie_keyword"
#TABLES_ENV = os.getenv("TABLES", "").strip()
TABLES_ENV = os.getenv("TABLES", "movie_info, movie_info_idx, movie_keyword, movie_link, name, person_info, role_type, title").strip()


# Útil para teste rápido. 0 = sem limite.
LIMIT_TABLE_ROWS = int(os.getenv("LIMIT_TABLE_ROWS", "0"))

# Mantém comportamento próximo ao script antigo: recria a tabela de embeddings.
DROP_EXISTING = os.getenv("DROP_EXISTING", "true").lower() in {"1", "true", "yes", "y"}

# Normalizar ajuda em busca por similaridade cosseno usando distância L2, mas altera a semântica do script antigo.
NORMALIZE_EMBEDDINGS = os.getenv("NORMALIZE_EMBEDDINGS", "false").lower() in {"1", "true", "yes", "y"}

# Remove colunas pouco úteis do texto da tupla.
SKIP_COLUMNS = {
    col.strip()
    for col in os.getenv("SKIP_COLUMNS", "md5sum").split(",")
    if col.strip()
}

# Evita textos gigantes por linha.
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "4000"))

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "."))
CSV_ROWS = OUTPUT_DIR / f"imdb_{MODEL_LABEL}_rows_ms.csv"
CSV_TABLES = OUTPUT_DIR / f"imdb_{MODEL_LABEL}_by_table_ms.csv"
CSV_TOTAL = OUTPUT_DIR / f"imdb_{MODEL_LABEL}_total_ms.csv"


def connect():
    return psycopg2.connect(**DB_CONFIG)


def setup_database_extension() -> None:
    """Garante que a extensão pgvector esteja disponível no banco."""
    conn = connect()
    try:
        with conn.cursor() as cur:
            try:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                conn.commit()
            except Exception as exc:
                conn.rollback()
                raise RuntimeError(
                    "A extensão pgvector não está instalada no container PostgreSQL. "
                    "Use uma imagem com pgvector, por exemplo: FROM pgvector/pgvector:pg15."
                ) from exc
    finally:
        conn.close()


def load_model():
    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("DEVICE=cuda foi definido, mas CUDA não está disponível.")

    if HF_TOKEN and login is not None:
        try:
            login(token=HF_TOKEN)
        except Exception:
            pass

    print(f"Carregando modelo: {MODEL_NAME}")
    print(f"Dispositivo: {DEVICE}")

    model = SentenceTransformer(MODEL_NAME, device=DEVICE, trust_remote_code=True)
    sample_emb = model.encode(["teste"], show_progress_bar=False)
    dim = len(sample_emb[0])

    print(f"Dimensão do embedding: {dim}\n")
    return model, dim


def get_source_tables(conn) -> list[str]:
    if TABLES_ENV:
        return [t.strip() for t in TABLES_ENV.split(",") if t.strip()]

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public'
              AND table_type = 'BASE TABLE'
            ORDER BY table_name;
            """
        )
        tables = [r[0] for r in cur.fetchall()]

    return [t for t in tables if not t.endswith("_embeddings")]


def get_primary_key_columns(conn, table: str) -> list[str]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT a.attname
            FROM pg_index i
            JOIN pg_class c ON c.oid = i.indrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum = ANY(i.indkey)
            WHERE n.nspname = 'public'
              AND c.relname = %s
              AND i.indisprimary
            ORDER BY array_position(i.indkey, a.attnum);
            """,
            (table,),
        )
        return [r[0] for r in cur.fetchall()]


def get_columns(conn, table: str) -> list[str]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name = %s
            ORDER BY ordinal_position;
            """,
            (table,),
        )
        return [r[0] for r in cur.fetchall()]


def count_rows(conn, table: str) -> int:
    with conn.cursor() as cur:
        cur.execute(sql.SQL("SELECT COUNT(*) FROM {};").format(sql.Identifier(table)))
        return int(cur.fetchone()[0])


def row_to_text(table: str, row: dict[str, Any], columns: Iterable[str]) -> str:
    parts = [f"table: {table}"]
    for col in columns:
        if col in SKIP_COLUMNS:
            continue
        value = row.get(col)
        if value is None:
            continue
        parts.append(f"{col}: {value}")

    text = " | ".join(parts)
    if len(text) > MAX_TEXT_CHARS:
        return text[:MAX_TEXT_CHARS]
    return text


def create_embedding_table(conn, table: str, pk_cols: list[str], dim: int) -> str:
    emb_table = f"{table}_{MODEL_LABEL}_embeddings"

    pk_cols_ddl = sql.SQL(", ").join(
        sql.SQL("{} TEXT").format(sql.Identifier(col)) for col in pk_cols
    )
    pk_key_ddl = sql.SQL(", ").join(sql.Identifier(col) for col in pk_cols)

    with conn.cursor() as cur:
        if DROP_EXISTING:
            cur.execute(sql.SQL("DROP TABLE IF EXISTS {};").format(sql.Identifier(emb_table)))

        cur.execute(
            sql.SQL(
                """
                CREATE TABLE IF NOT EXISTS {} (
                    {},
                    embedding VECTOR({}),
                    PRIMARY KEY ({})
                );
                """
            ).format(
                sql.Identifier(emb_table),
                pk_cols_ddl,
                sql.SQL(str(dim)),
                pk_key_ddl,
            )
        )
    conn.commit()
    return emb_table


def build_insert_sql(conn, emb_table: str, pk_cols: list[str]) -> str:
    insert_cols = pk_cols + ["embedding"]
    insert_cols_sql = sql.SQL(", ").join(sql.Identifier(c) for c in insert_cols)
    conflict_cols_sql = sql.SQL(", ").join(sql.Identifier(c) for c in pk_cols)

    stmt = sql.SQL(
        """
        INSERT INTO {} ({}) VALUES %s
        ON CONFLICT ({}) DO UPDATE
        SET embedding = EXCLUDED.embedding
        """
    ).format(
        sql.Identifier(emb_table),
        insert_cols_sql,
        conflict_cols_sql,
    )
    return stmt.as_string(conn)


def insert_batch(
    conn,
    model,
    table: str,
    emb_table: str,
    pk_cols: list[str],
    columns: list[str],
    batch: list[dict[str, Any]],
    rows_writer,
) -> tuple[int, float]:
    texts = [row_to_text(table, row, columns) for row in batch]
    ids = [[str(row[col]) for col in pk_cols] for row in batch]

    t0 = time.perf_counter()
    embs = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        normalize_embeddings=NORMALIZE_EMBEDDINGS,
    )
    dt = time.perf_counter() - t0

    per_ms = (dt * 1000.0) / len(batch)
    values = [tuple(pk_vals + [emb.tolist()]) for pk_vals, emb in zip(ids, embs)]

    insert_sql = build_insert_sql(conn, emb_table, pk_cols)
    with conn.cursor() as cur:
        execute_values(cur, insert_sql, values, page_size=BATCH_SIZE)
    conn.commit()

    for pk_list in ids:
        rows_writer.writerow([table, "-".join(pk_list), f"{per_ms:.3f}"])

    return len(batch), dt


def process_table_keyset(
    conn,
    model,
    table: str,
    emb_table: str,
    pk_cols: list[str],
    columns: list[str],
    total_rows: int,
    rows_writer,
) -> tuple[int, list[float], float]:
    """Processa tabelas JOB, que usam id inteiro como PK, com commit por lote."""
    inserted = 0
    total_encode_time = 0.0
    times = []
    last_id = -1

    while True:
        if LIMIT_TABLE_ROWS and inserted >= LIMIT_TABLE_ROWS:
            break

        current_batch_size = BATCH_SIZE
        if LIMIT_TABLE_ROWS:
            current_batch_size = min(BATCH_SIZE, LIMIT_TABLE_ROWS - inserted)

        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                sql.SQL(
                    "SELECT {} FROM {} WHERE {} > %s ORDER BY {} LIMIT %s;"
                ).format(
                    sql.SQL(", ").join(sql.Identifier(c) for c in columns),
                    sql.Identifier(table),
                    sql.Identifier("id"),
                    sql.Identifier("id"),
                ),
                (last_id, current_batch_size),
            )
            batch = cur.fetchall()

        if not batch:
            break

        n, dt = insert_batch(conn, model, table, emb_table, pk_cols, columns, batch, rows_writer)
        inserted += n
        total_encode_time += dt
        per_ms = (dt * 1000.0) / n
        times.append(per_ms)
        last_id = max(int(row["id"]) for row in batch)

        denom = LIMIT_TABLE_ROWS if LIMIT_TABLE_ROWS else total_rows
        print(f"  {inserted}/{denom} ({inserted * 100.0 / denom:.2f}%) | {per_ms:.3f} ms/linha")

    return inserted, times, total_encode_time


def process_table_cursor(
    conn,
    model,
    table: str,
    emb_table: str,
    pk_cols: list[str],
    columns: list[str],
    total_rows: int,
    rows_writer,
) -> tuple[int, list[float], float]:
    """Fallback genérico para tabelas sem PK id inteira."""
    inserted = 0
    total_encode_time = 0.0
    times = []

    stream_cur = conn.cursor(name=f"csr_{table}", cursor_factory=RealDictCursor)
    stream_cur.itersize = BATCH_SIZE * 4
    stream_cur.execute(
        sql.SQL("SELECT {} FROM {};").format(
            sql.SQL(", ").join(sql.Identifier(c) for c in columns),
            sql.Identifier(table),
        )
    )

    try:
        while True:
            if LIMIT_TABLE_ROWS and inserted >= LIMIT_TABLE_ROWS:
                break

            current_batch_size = BATCH_SIZE
            if LIMIT_TABLE_ROWS:
                current_batch_size = min(BATCH_SIZE, LIMIT_TABLE_ROWS - inserted)

            batch = stream_cur.fetchmany(current_batch_size)
            if not batch:
                break

            n, dt = insert_batch(conn, model, table, emb_table, pk_cols, columns, batch, rows_writer)
            inserted += n
            total_encode_time += dt
            per_ms = (dt * 1000.0) / n
            times.append(per_ms)

            denom = LIMIT_TABLE_ROWS if LIMIT_TABLE_ROWS else total_rows
            print(f"  {inserted}/{denom} ({inserted * 100.0 / denom:.2f}%) | {per_ms:.3f} ms/linha")
    finally:
        stream_cur.close()

    return inserted, times, total_encode_time


# =========================
# Execução principal
# =========================
def process_embeddings() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    setup_database_extension()
    model, dim = load_model()

    conn = connect()
    conn.autocommit = False
    register_vector(conn)

    total_encode_time = 0.0

    try:
        tables = get_source_tables(conn)
        print("Tabelas selecionadas:", tables, "\n")

        with open(CSV_ROWS, "w", newline="", encoding="utf-8") as rows_f, \
             open(CSV_TABLES, "w", newline="", encoding="utf-8") as tables_f:

            rows_writer = csv.writer(rows_f)
            tables_writer = csv.writer(tables_f)
            rows_writer.writerow(["table", "original_id", "time_ms"])
            tables_writer.writerow(["table", "avg_ms", "n_batches", "rows"])

            for table in tables:
                print(f"\n--- {table} ---")

                pk_cols = get_primary_key_columns(conn, table)
                if not pk_cols:
                    print("Sem chave primária. Ignorando.")
                    continue

                columns = get_columns(conn, table)
                total_rows = count_rows(conn, table)
                print(f"PK: {pk_cols}")
                print(f"Linhas: {total_rows}")

                if total_rows == 0:
                    continue

                emb_table = create_embedding_table(conn, table, pk_cols, dim)
                print(f"Tabela de embeddings: {emb_table}")

                try:
                    if pk_cols == ["id"] and "id" in columns:
                        inserted, times, dt = process_table_keyset(
                            conn, model, table, emb_table, pk_cols, columns, total_rows, rows_writer
                        )
                    else:
                        inserted, times, dt = process_table_cursor(
                            conn, model, table, emb_table, pk_cols, columns, total_rows, rows_writer
                        )
                except Exception:
                    conn.rollback()
                    traceback.print_exc()
                    raise

                total_encode_time += dt

                if times:
                    avg = sum(times) / len(times)
                    tables_writer.writerow([table, f"{avg:.3f}", len(times), inserted])
                    tables_f.flush()
                    rows_f.flush()
                    print(f"→ {inserted} linhas processadas | média {avg:.3f} ms/linha")

    finally:
        conn.close()

    with open(CSV_TOTAL, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["total_ms"])
        writer.writerow([round(total_encode_time * 1000.0, 3)])

    print(f"\nFinalizado | Tempo total de encode: {total_encode_time / 60.0:.2f} min")
    print(f"CSV por linha: {CSV_ROWS}")
    print(f"CSV por tabela: {CSV_TABLES}")
    print(f"CSV total: {CSV_TOTAL}\n")


if __name__ == "__main__":
    process_embeddings()
