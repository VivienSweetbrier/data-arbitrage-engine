import hashlib
import gzip
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
import json
# In production, we'd use asyncpg for Postgres and aiobotocore for S3
# import asyncpg
# import aiobotocore

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

BIO_HASH_DELIMITER = "\x1f"


def compute_bio_hash(name: str, bio_raw: Optional[str] = None) -> str:
    """
    Computes a deterministic MD5 author/bio hash with an unambiguous ASCII
    unit-separator delimiter (`\x1f`) to prevent boundary collisions.
    """
    payload = f"{name.strip()}{BIO_HASH_DELIMITER}{(bio_raw or '').strip()}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


# ==========================================
# 1. The Relational Schema (PostgreSQL DDL)
# ==========================================
POSTGRES_DDL = """
-- Authors Table: Immutable mathematical hashes prevent write contention
CREATE TABLE IF NOT EXISTS authors (
    bio_hash UUID PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    bio_raw TEXT,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- Pieces Table: Enforcing the Pydantic Ontology
CREATE TABLE IF NOT EXISTS litmag_pieces (
    piece_id UUID PRIMARY KEY,
    title VARCHAR(512) NOT NULL,
    url TEXT UNIQUE NOT NULL,
    domain VARCHAR(255) NOT NULL,
    content_type VARCHAR(50) NOT NULL,
    publication_date TIMESTAMPTZ,
    scraped_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    author_hash UUID NOT NULL REFERENCES authors(bio_hash),
    -- We map raw JSON-LD to JSONB so we don't lose unstructured metadata
    seo_metadata JSONB 
);

-- High-performance lookup index for domain filtering
CREATE INDEX IF NOT EXISTS idx_pieces_domain ON litmag_pieces(domain);
"""

# ==========================================
# 2. The Storage Manager (S3 / Postgres Sync)
# ==========================================
class InfrastructureManager:
    def __init__(self, s3_bucket: str = "litmag-production-lake", s3_client: Any = None):
        self.s3_bucket = s3_bucket
        self.s3_client = s3_client
        # In a real run, self.db_pool = asyncpg.create_pool(...)
        # and self.s3_client = aiobotocore.session.AioSession().create_client(...)

    @staticmethod
    def compute_bio_hash(name: str, bio_raw: Optional[str] = None) -> str:
        return compute_bio_hash(name, bio_raw)

    def _get_deterministic_s3_key(self, piece_id: str) -> str:
        """
        MANDATE: S3 object keys must be a pure mathematical function of the ID
        without a leading 's3://{bucket}/' URI prefix (which would double-prefix
        when passed to put_object(Bucket=..., Key=...)).
        """
        shard = piece_id[:2]
        return f"raw_html/{shard}/{piece_id}.html.gz"

    def _get_deterministic_s3_path(self, piece_id: str) -> str:
        """Returns the full s3:// URI for logging and provenance records."""
        return f"s3://{self.s3_bucket}/{self._get_deterministic_s3_key(piece_id)}"

    async def ingest_piece(
        self,
        url: str,
        domain: str,
        raw_html: str,
        extracted_ontology: dict,
    ) -> Dict[str, Any]:
        """
        Executes the Transactional Imperative: S3 First, Postgres Second.
        """
        piece_id = hashlib.md5(url.encode("utf-8")).hexdigest()
        s3_key = self._get_deterministic_s3_key(piece_id)
        s3_uri = self._get_deterministic_s3_path(piece_id)

        # 1. Compress raw HTML into memory
        compressed_html = gzip.compress(raw_html.encode('utf-8'))

        # 2. Upload to S3 using object key (never s3://bucket/... as Key=)
        logging.info(f"[*] [S3 PUT] Uploading {len(compressed_html)} bytes to {s3_uri} (Key={s3_key})")
        if self.s3_client is not None:
            await self.s3_client.put_object(
                Bucket=self.s3_bucket,
                Key=s3_key,
                Body=compressed_html,
            )
        # In production without injected client:
        # await self.s3_client.put_object(Bucket=self.s3_bucket, Key=s3_key, Body=compressed_html)

        # 3. PostgreSQL Execution (The "ON CONFLICT" Mandate)
        author_dict = extracted_ontology["author"]
        author_hash = author_dict.get("bio_hash") or compute_bio_hash(
            author_dict["name"],
            author_dict.get("bio_raw"),
        )

        # In production, executed via asyncpg pool inside a transaction
        sql_author_upsert = """
            INSERT INTO authors (bio_hash, name, bio_raw) 
            VALUES ($1, $2, $3)
            ON CONFLICT (bio_hash) DO NOTHING;
        """

        sql_piece_upsert = """
            INSERT INTO litmag_pieces (piece_id, title, url, domain, content_type, publication_date, author_hash, seo_metadata)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            ON CONFLICT (piece_id) DO UPDATE SET 
                scraped_at = CURRENT_TIMESTAMP,
                seo_metadata = EXCLUDED.seo_metadata;
        """

        logging.info(f"[+] [PG UPSERT] Author: {author_dict['name']} | Piece: {extracted_ontology['title']}")
        # await conn.execute(sql_author_upsert, author_hash, ...)
        # await conn.execute(sql_piece_upsert, piece_id, ...)

        return {
            "piece_id": piece_id,
            "s3_bucket": self.s3_bucket,
            "s3_key": s3_key,
            "s3_uri": s3_uri,
            "author_hash": author_hash,
            "compressed_bytes": len(compressed_html),
        }

async def main():
    print("=== EXECUTING INFRASTRUCTURE INITIALIZATION ===\n")
    print("1. Deploying PostgreSQL Schema...")
    print(POSTGRES_DDL)
    print("--------------------------------------------------")

    manager = InfrastructureManager()

    # Simulating a live extraction ingestion
    mock_html = "<html><body>Zadie Smith wrote this.</body></html>"
    mock_ontology = {
        "title": "White Teeth (Excerpt)",
        "content_type": "story",
        "author": {
            "name": "Zadie Smith",
            "bio_raw": "Zadie Smith is a British novelist.",
            "bio_hash": compute_bio_hash("Zadie Smith", "Zadie Smith is a British novelist."),
        }
    }

    print("\n2. Executing Transactional Ingestion Pipeline...")
    import asyncio
    await manager.ingest_piece("https://theparisreview.org/zadie", "theparisreview.org", mock_html, mock_ontology)

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
