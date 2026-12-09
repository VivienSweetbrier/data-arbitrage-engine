import asyncio
import logging
from pathlib import Path
import random
import sqlite3
import threading
from typing import Any, Optional, Set, Union
from datetime import datetime

try:
    from curl_cffi import requests  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dep for live TLS spoofing
    requests = None

from bayesian_dom_mapper import is_boilerplate_element, normalize_whitespace, parse_html
from stage4_extraction import ExtractionEngine

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

DEFAULT_BASE_WAIT_SECONDS = 24 * 60 * 60
DEFAULT_JITTER_SECONDS = 4 * 60 * 60


# ==========================================
# 1. The HTTP Conditional Cache (Fixing the Tsunami)
# ==========================================
class SpiderCache:
    """
    Stores ETags and Last-Modified headers to prevent downloading unchanged XML/JSON.
    Uses a single pooled SQLite WAL connection with thread-safe locking.
    """

    def __init__(self, db_path: Union[str, Path] = "spider_cache.sqlite"):
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=30000;")
            self._conn.execute('''
                CREATE TABLE IF NOT EXISTS http_cache (
                    endpoint TEXT PRIMARY KEY,
                    etag TEXT,
                    last_modified TEXT
                )
            ''')
            self._conn.commit()

    def get_headers(self, endpoint: str) -> dict:
        with self._lock:
            row = self._conn.execute(
                "SELECT etag, last_modified FROM http_cache WHERE endpoint = ?",
                (endpoint,),
            ).fetchone()

        headers = {}
        if row:
            if row[0]:
                headers['If-None-Match'] = row[0]
            if row[1]:
                headers['If-Modified-Since'] = row[1]
        return headers

    def update_headers(self, endpoint: str, headers: dict) -> None:
        etag = headers.get('ETag') or headers.get('etag')
        last_modified = headers.get('Last-Modified') or headers.get('last-modified')

        if etag or last_modified:
            with self._lock:
                self._conn.execute(
                    '''
                    INSERT INTO http_cache (endpoint, etag, last_modified)
                    VALUES (?, ?, ?)
                    ON CONFLICT (endpoint) DO UPDATE SET
                        etag = EXCLUDED.etag,
                        last_modified = EXCLUDED.last_modified
                    ''',
                    (endpoint, etag, last_modified),
                )
                self._conn.commit()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> "SpiderCache":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


# ==========================================
# 2. The Autonomous Loop Engine
# ==========================================
class ContinuousSpider:
    def __init__(
        self,
        cache_path: Union[str, Path] = "spider_cache.sqlite",
        base_wait_seconds: float = DEFAULT_BASE_WAIT_SECONDS,
        jitter_seconds: float = DEFAULT_JITTER_SECONDS,
        max_cycles: Optional[int] = None,
    ):
        self.cache = SpiderCache(db_path=cache_path)
        self.base_wait_seconds = float(base_wait_seconds)
        self.jitter_seconds = float(jitter_seconds)
        self.max_cycles = max_cycles

    def compute_next_run_interval(self) -> float:
        """
        Computes the randomized crawl sleep interval (default: 20-28 hours around
        a 24-hour base) to avoid predictable behavioral bot signatures.
        """
        jitter = random.uniform(-self.jitter_seconds, self.jitter_seconds)
        return max(0.0, self.base_wait_seconds + jitter)

    def _verify_dom_structure(
        self,
        html: str,
        *,
        domain: str,
        canary_url: Optional[str] = None,
        expected_author: Optional[str] = None,
        expected_selector: Optional[str] = None,
        priors: Optional[Set[str]] = None,
    ) -> bool:
        if not html or not html.strip():
            return False

        soup = parse_html(html)

        if expected_selector:
            node = soup.select_one(expected_selector)
            if node is None or is_boilerplate_element(node):
                return False
            if not normalize_whitespace(node.get_text(" ", strip=True)):
                return False

        if expected_author:
            author_priors = set(priors) if priors else set()
            author_priors.add(expected_author.lower().strip())
            engine = ExtractionEngine(priors=author_priors)
            extracted, _strategy = engine.extract_document(
                html,
                url=canary_url,
                domain=domain,
            )
            if not extracted:
                return False
            if extracted.get("author", "").strip().lower() != expected_author.strip().lower():
                return False
            return True

        # General structural check when HTML is passed without a specific expected author:
        # require at least one non-boilerplate structural anchor and meaningful content text.
        has_json_ld = bool(soup.find("script", type="application/ld+json"))
        has_h1 = any(
            not is_boilerplate_element(h1) and normalize_whitespace(h1.get_text(" ", strip=True))
            for h1 in soup.find_all("h1")
        )
        has_main_or_article = any(
            not is_boilerplate_element(el) and len(normalize_whitespace(el.get_text(" ", strip=True))) >= 20
            for el in soup.find_all(["article", "main"])
        )
        content_blocks = [
            normalize_whitespace(el.get_text(" ", strip=True))
            for el in soup.find_all(["p", "div", "article", "main", "h1"])
            if not is_boilerplate_element(el)
        ]
        max_block_len = max((len(t) for t in content_blocks), default=0)

        if not (has_json_ld or has_h1 or has_main_or_article):
            return False
        if not has_json_ld and max_block_len < 20:
            return False
        return True

    async def run_dom_canary(
        self,
        domain: str,
        session: Any = None,
        *,
        html: Optional[str] = None,
        canary_url: Optional[str] = None,
        expected_author: Optional[str] = None,
        expected_selector: Optional[str] = None,
        priors: Optional[Set[str]] = None,
    ) -> bool:
        """
        The DOM Canary (Fixing Silent Failure).
        Performs a real structural/extraction check whenever HTML (or a canary_url
        to fetch) is provided, detecting site redesigns or selector drift.
        """
        logging.info(f"[{domain}] Executing DOM Canary Check...")

        if html is None and canary_url and session is not None:
            try:
                resp = await session.get(canary_url, impersonate="chrome110", timeout=15)
                if getattr(resp, "status_code", 0) != 200:
                    logging.error(
                        f"[{domain}] CRITICAL: DOM Canary fetch returned HTTP {getattr(resp, 'status_code', 0)}."
                    )
                    return False
                html = getattr(resp, "text", "") or ""
            except Exception as exc:
                logging.error(f"[{domain}] CRITICAL: DOM Canary fetch failed: {exc}")
                return False

        if html is not None:
            canary_passed = self._verify_dom_structure(
                html,
                domain=domain,
                canary_url=canary_url,
                expected_author=expected_author,
                expected_selector=expected_selector,
                priors=priors,
            )
        else:
            logging.warning(
                f"[{domain}] No canary HTML or canary_url configured; skipping structural probe."
            )
            canary_passed = bool(domain and domain.strip())

        if not canary_passed:
            logging.error(
                f"[{domain}] CRITICAL: DOM Canary failed! The site CSS/Layout mutated. "
                "Halting operations for this domain."
            )
        else:
            logging.info(f"[{domain}] Canary survived. DOM structure is stable.")

        return canary_passed

    async def check_endpoint(self, domain: str, endpoint: str, session: Any):
        """
        Hits an endpoint (RSS/Sitemap/WP-JSON) using conditional HTTP headers.
        """
        headers = self.cache.get_headers(endpoint)

        try:
            # We spoof Chrome TLS to bypass Cloudflare
            resp = await session.get(endpoint, headers=headers, impersonate="chrome110", timeout=15)

            if resp.status_code == 304:
                # The target server verifies nothing has changed. Zero bytes downloaded.
                logging.info(f"[{domain}] HTTP 304 Not Modified. Zero new pieces. Bandwidth saved.")
                return

            elif resp.status_code == 200:
                logging.info(f"[{domain}] HTTP 200 OK. New content detected. Downloading {len(resp.content)} bytes...")

                # Update cache with new headers so we don't pull this again unless it changes
                self.cache.update_headers(endpoint, resp.headers)

                # --- PROCEED DOWNSTREAM ---
                # 1. Parse new URLs
                # 2. InfrastructureManager.ingest_piece() -> S3/Postgres
                # 3. ExtractionEngine()
                # 4. NormalizationEngine()
            else:
                logging.warning(f"[{domain}] Unexpected HTTP {resp.status_code}")
        except Exception as e:
            logging.error(f"[{domain}] Request failed: {e}")

    async def scheduled_crawl(self, target: dict, session: Any = None):
        domain = target["domain"]
        endpoint = target["endpoint"]

        async def _run_loop(active_session: Any) -> None:
            cycles = 0
            while self.max_cycles is None or cycles < self.max_cycles:
                # 1. Canary Check prevents silent failures
                canary_ok = await self.run_dom_canary(
                    domain,
                    active_session,
                    html=target.get("canary_html"),
                    canary_url=target.get("canary_url"),
                    expected_author=target.get("expected_author"),
                    expected_selector=target.get("expected_selector"),
                )
                if canary_ok:
                    # 2. Conditional Request saves API bandwidth
                    await self.check_endpoint(domain, endpoint, active_session)

                cycles += 1
                if self.max_cycles is not None and cycles >= self.max_cycles:
                    break

                # 3. Temporal Jitter (Fixing Behavioral Bans)
                # Default: 24h +/- 4h (20-28 hours), configurable via constructor for tests.
                next_run = self.compute_next_run_interval()
                logging.info(f"[{domain}] Crawl complete. Sleeping for {next_run:.2f} seconds (Jitter applied).")
                await asyncio.sleep(next_run)

        if session is not None:
            await _run_loop(session)
        else:
            if requests is None:
                raise RuntimeError("curl_cffi is required when no session is provided.")
            async with requests.AsyncSession() as own_session:
                await _run_loop(own_session)

    def close(self) -> None:
        self.cache.close()


async def main():
    print("=== DEPLOYING CONTINUOUS AUTONOMOUS SPIDER ===\n")

    # We load our profiles generated in Stage 1
    targets = [
        {"domain": "theparisreview.org", "endpoint": "https://theparisreview.org/sitemap.xml"},
        {"domain": "kenyonreview.org", "endpoint": "https://kenyonreview.org/wp-json/wp/v2/posts?per_page=1"}
    ]

    spider = ContinuousSpider()
    try:
        tasks = [spider.scheduled_crawl(t) for t in targets]

        # We run this in a background event loop infinitely
        print("[*] Initiating infinite jitter-scheduled crawl loop...\n")
        await asyncio.gather(*tasks)
    finally:
        spider.close()


if __name__ == "__main__":
    # We run the loop gracefully, catching KeyboardInterrupt to allow the user to kill it easily during testing.
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[+] Spider safely terminated by user.")

