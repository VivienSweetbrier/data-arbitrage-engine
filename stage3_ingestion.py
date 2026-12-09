import asyncio
import logging
import os
from pathlib import Path
import random
import secrets
import sqlite3
import threading
import time
from typing import Dict, Optional, Union
from urllib.parse import urlparse

try:
    from curl_cffi import requests  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dep for live TLS spoofing
    requests = None

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

TRANSIENT_STATUS_CODES = frozenset({429, 502, 503, 504})
RETRIABLE_CACHED_STATUS_CODES = frozenset({0, 429, 502, 503, 504})
PERMANENT_ERROR_STATUS_CODES = frozenset({400, 404, 410})


def atomic_write_bytes(dest_path: Union[str, Path], data: bytes) -> Path:
    """
    Atomically writes bytes to dest_path using a same-directory temporary file
    (`.tmp.<pid>.<rand>`) followed by os.replace, preventing partial writes on crash.
    """
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}")
    try:
        with open(tmp_path, "wb") as f_out:
            f_out.write(data)
            f_out.flush()
            os.fsync(f_out.fileno())
        os.replace(tmp_path, dest)
        return dest
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def atomic_write_text(
    dest_path: Union[str, Path],
    text: str,
    encoding: str = "utf-8",
) -> Path:
    """Atomically writes UTF-8 text to dest_path via atomic_write_bytes."""
    return atomic_write_bytes(dest_path, text.encode(encoding))


class DataLake:
    """
    The immutable storage layer backed by a single pooled SQLite WAL connection
    with thread-safe locking and transient-failure re-fetch support.
    """

    def __init__(self, db_path: Union[str, Path] = "raw_html_lake.sqlite"):
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._domain_locks: Dict[str, asyncio.Lock] = {}
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=30000;")
            self._conn.execute('''
                CREATE TABLE IF NOT EXISTS raw_pages (
                    url TEXT PRIMARY KEY,
                    domain TEXT,
                    html_content TEXT,
                    status_code INTEGER,
                    fetched_at REAL
                )
            ''')
            self._conn.execute('CREATE INDEX IF NOT EXISTS idx_domain ON raw_pages(domain)')
            self._conn.commit()

    def get_domain_lock(self, domain: str) -> asyncio.Lock:
        lock = self._domain_locks.get(domain)
        if lock is None:
            lock = asyncio.Lock()
            self._domain_locks[domain] = lock
        return lock

    def get_status(self, url: str) -> Optional[int]:
        with self._lock:
            cursor = self._conn.execute(
                "SELECT status_code FROM raw_pages WHERE url = ?",
                (url,),
            )
            row = cursor.fetchone()
            return int(row[0]) if row is not None and row[0] is not None else None

    def is_cached(self, url: str) -> bool:
        """
        Returns True only for finalized responses (e.g. 200 or permanent 4xx).
        Prior transient failures (0, 429, 502, 503, 504) remain eligible for re-fetch.
        """
        status = self.get_status(url)
        if status is None:
            return False
        return status not in RETRIABLE_CACHED_STATUS_CODES

    def save(self, url: str, domain: str, html: str, status: int) -> None:
        """
        Persists a response using ON CONFLICT(url) DO UPDATE so prior transient rows
        (0, 429, 502, 503, 504) can be cleanly replaced once a later fetch succeeds.
        """
        with self._lock:
            self._conn.execute(
                '''
                INSERT INTO raw_pages (url, domain, html_content, status_code, fetched_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    domain = excluded.domain,
                    html_content = excluded.html_content,
                    status_code = excluded.status_code,
                    fetched_at = excluded.fetched_at
                WHERE raw_pages.status_code IN (0, 429, 502, 503, 504)
                   OR excluded.status_code = 200
                ''',
                (url, domain, html, int(status), time.time()),
            )
            self._conn.commit()

    async def is_cached_async(self, url: str) -> bool:
        return await asyncio.to_thread(self.is_cached, url)

    async def save_async(self, url: str, domain: str, html: str, status: int) -> None:
        await asyncio.to_thread(self.save, url, domain, html, status)

    def get_counts(self):
        with self._lock:
            success_count = self._conn.execute(
                "SELECT COUNT(*) FROM raw_pages WHERE status_code = 200"
            ).fetchone()[0]
            fail_count = self._conn.execute(
                "SELECT COUNT(*) FROM raw_pages WHERE status_code != 200"
            ).fetchone()[0]
            return success_count, fail_count

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> "DataLake":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


async def fetch_url(
    session,
    url: str,
    data_lake: DataLake,
    semaphore: asyncio.Semaphore,
    domain_locks: Optional[Dict[str, asyncio.Lock]] = None,
    *,
    max_retries: int = 3,
    base_backoff: float = 0.5,
    request_delay: float = 0.2,
    timeout: float = 20.0,
) -> Optional[int]:
    """
    Fetches a URL with per-domain asyncio.Lock serialization, global semaphore
    concurrency bounds, and transient (429/502/503/504/timeout) vs permanent
    (400/404) error discrimination. Transient failures are retried with jittered
    exponential backoff and are never permanently blacklisted as status_code=0.
    """
    domain = urlparse(url).netloc

    if await data_lake.is_cached_async(url):
        return data_lake.get_status(url)

    if domain_locks is not None:
        domain_lock = domain_locks.setdefault(domain, asyncio.Lock())
    else:
        domain_lock = data_lake.get_domain_lock(domain)

    async with domain_lock:
        if await data_lake.is_cached_async(url):
            return data_lake.get_status(url)

        for attempt in range(max_retries + 1):
            try:
                async with semaphore:
                    if request_delay > 0:
                        await asyncio.sleep(request_delay)
                    resp = await session.get(url, impersonate="chrome110", timeout=timeout)

                status = int(resp.status_code)
                body = getattr(resp, "text", "") or ""

                if status == 200:
                    await data_lake.save_async(url, domain, body, status)
                    logging.info(f"[+] 200 OK: {url}")
                    return status

                if status in TRANSIENT_STATUS_CODES:
                    logging.warning(
                        f"[!] Transient HTTP {status} (attempt {attempt + 1}/{max_retries + 1}): {url}"
                    )
                    if attempt < max_retries:
                        delay = base_backoff * (2 ** attempt) + random.uniform(0.0, base_backoff)
                        await asyncio.sleep(delay)
                        continue
                    logging.error(
                        f"[-] Transient HTTP {status} exhausted retries for {url}; "
                        "not permanently blacklisting."
                    )
                    return status

                # Permanent failure (e.g. 400, 404, 410) -> cache without retrying
                await data_lake.save_async(url, domain, body, status)
                logging.warning(f"[!] Permanent HTTP {status}: {url}")
                return status

            except Exception as exc:
                logging.warning(
                    f"[-] Transient network/timeout error (attempt {attempt + 1}/{max_retries + 1}) "
                    f"{url}: {exc}"
                )
                if attempt < max_retries:
                    delay = base_backoff * (2 ** attempt) + random.uniform(0.0, base_backoff)
                    await asyncio.sleep(delay)
                    continue
                logging.error(
                    f"[-] Network/timeout error exhausted retries for {url}; "
                    "not permanently blacklisting as status_code=0."
                )
                return None

    return None


async def main():
    print("=== STAGE 3: DATA INGESTION (DATA LAKE) ===")

    if requests is None:
        raise RuntimeError("curl_cffi is required to run live Stage 3 ingestion.")

    if not os.path.exists("url_queue.txt"):
        print("[!] url_queue.txt not found. Did Stage 2 finish?")
        return

    with open("url_queue.txt", "r", encoding="utf-8") as f:
        urls = [line.strip() for line in f.readlines() if line.strip()]

    print(f"[*] Found {len(urls)} URLs. Commencing async ingestion...")

    # 15 concurrent connections globally, serialized per domain via domain_locks
    semaphore = asyncio.Semaphore(15)
    domain_locks: Dict[str, asyncio.Lock] = {}

    with DataLake() as lake:
        async with requests.AsyncSession() as session:
            tasks = [
                fetch_url(session, url, lake, semaphore, domain_locks=domain_locks)
                for url in urls
            ]
            await asyncio.gather(*tasks)

        success_count, fail_count = lake.get_counts()

    print(f"\n[+] Stage 3 Complete.")
    print(f"    -> {success_count} Pages successfully cached (HTTP 200).")
    print(f"    -> {fail_count} Pages failed or returned non-200.")


if __name__ == "__main__":
    asyncio.run(main())

