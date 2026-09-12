import asyncio
import aiohttp
import sqlite3
import time
from typing import List, Dict, Optional
from urllib.parse import urlparse
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ==========================================
# 1. The Data Lake (Raw HTML Storage)
# ==========================================
class HTMLDataLake:
    """
    Stores raw HTML so we never have to scrape the same URL twice.
    This protects against the "Extract and Discard" fallacy.
    """
    def __init__(self, db_path: str = "raw_html_lake.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS raw_pages (
                    url TEXT PRIMARY KEY,
                    domain TEXT,
                    html_content TEXT,
                    status_code INTEGER,
                    fetched_at REAL
                )
            ''')
            # Index on domain for fast domain-level batching later
            conn.execute('CREATE INDEX IF NOT EXISTS idx_domain ON raw_pages(domain)')

    def get_cached_html(self, url: str) -> Optional[str]:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT html_content FROM raw_pages WHERE url = ?', (url,))
            result = cursor.fetchone()
            return result[0] if result else None

    def save_html(self, url: str, domain: str, html: str, status_code: int):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                INSERT OR REPLACE INTO raw_pages (url, domain, html_content, status_code, fetched_at)
                VALUES (?, ?, ?, ?, ?)
            ''', (url, domain, html, status_code, time.time()))

# ==========================================
# 2. The Extraction Harness (Safety & Limits)
# ==========================================
class ExtractionHarness:
    """
    Connects our system to the external web safely.
    Implements rate-limiting, error handling, and respects target servers.
    """
    def __init__(self, data_lake: HTMLDataLake, max_concurrent: int = 10, delay_per_domain: float = 1.0):
        self.data_lake = data_lake
        self.max_concurrent = max_concurrent
        self.delay_per_domain = delay_per_domain
        
        # Domain-specific locks to ensure we don't hammer a single website
        self.domain_locks: Dict[str, asyncio.Lock] = {}
        # Global semaphore for total connection limits
        self.global_semaphore = asyncio.Semaphore(max_concurrent)

    def _get_domain(self, url: str) -> str:
        return urlparse(url).netloc

    def _get_domain_lock(self, domain: str) -> asyncio.Lock:
        if domain not in self.domain_locks:
            self.domain_locks[domain] = asyncio.Lock()
        return self.domain_locks[domain]

    async def _fetch_single(self, session: aiohttp.ClientSession, url: str) -> Optional[str]:
        """Fetches a single URL with strict safety controls."""
        domain = self._get_domain(url)
        
        # Check Data Lake first (Cache Hit)
        cached_html = self.data_lake.get_cached_html(url)
        if cached_html:
            logging.info(f"[CACHE HIT] {url}")
            return cached_html

        # Cache Miss - We must hit the live web safely
        domain_lock = self._get_domain_lock(domain)
        
        async with self.global_semaphore:
            async with domain_lock:
                logging.info(f"[FETCHING] {url}")
                try:
                    async with session.get(url, timeout=10) as response:
                        html = await response.text()
                        status = response.status
                        
                        # Save to our Data Lake immediately
                        self.data_lake.save_html(url, domain, html, status)
                        
                        # Enforce respectful delay between hits to the SAME domain
                        await asyncio.sleep(self.delay_per_domain)
                        
                        return html if status == 200 else None
                except Exception as e:
                    logging.error(f"[ERROR] Failed to fetch {url}: {str(e)}")
                    return None

    async def run_ingestion(self, urls: List[str]) -> Dict[str, str]:
        """
        Takes an arbitrary list of URLs and processes them through the safe harness.
        Returns a mapping of {url: html_content}.
        """
        results = {}
        # Use a connection pool to manage sockets efficiently
        connector = aiohttp.TCPConnector(limit=self.max_concurrent)
        
        # Masquerade safely to prevent trivial blocks, but remain identifiable if needed
        headers = {'User-Agent': 'ResearchBot/1.0 (BayesianDOMParser)'}
        
        async with aiohttp.ClientSession(connector=connector, headers=headers) as session:
            tasks = [self._fetch_single(session, url) for url in urls]
            html_responses = await asyncio.gather(*tasks)
            
            for url, html in zip(urls, html_responses):
                if html:
                    results[url] = html
                    
        return results

# ==========================================
# 3. Execution Entrypoint
# ==========================================
async def main():
    lake = HTMLDataLake()
    
    # 1. Instantiate the Harness with Safety Limits
    # (Max 5 connections globally, 2 seconds between hits to the same domain)
    harness = ExtractionHarness(lake, max_concurrent=5, delay_per_domain=2.0)
    
    # 2. Arbitrary Dataset URLs (Mock)
    target_urls = [
        "https://example.com/page1",
        "https://example.com/page2",
        "https://example.org/about",
    ]
    
    # 3. Run the async ingestion
    logging.info("Starting ingestion harness...")
    fetched_data = await harness.run_ingestion(target_urls)
    logging.info(f"Successfully processed {len(fetched_data)} pages.")
    
    # 4. At this point, the raw HTML is permanently safe in 'raw_html_lake.db'.
    # We would pass 'fetched_data' into the Bayesian Judge here.

if __name__ == "__main__":
    asyncio.run(main())
