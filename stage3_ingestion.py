import asyncio
from curl_cffi import requests
import sqlite3
import time
from urllib.parse import urlparse
import logging
import os

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

class DataLake:
    """
    The immutable storage layer. Raw HTML is written here and never deleted.
    """
    def __init__(self, db_path="raw_html_lake.sqlite"):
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
            conn.execute('CREATE INDEX IF NOT EXISTS idx_domain ON raw_pages(domain)')
            
    def is_cached(self, url):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1 FROM raw_pages WHERE url = ?", (url,))
            return cursor.fetchone() is not None

    def save(self, url, domain, html, status):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                INSERT OR IGNORE INTO raw_pages (url, domain, html_content, status_code, fetched_at)
                VALUES (?, ?, ?, ?, ?)
            ''', (url, domain, html, status, time.time()))


async def fetch_url(session, url, data_lake, semaphore):
    domain = urlparse(url).netloc
    
    if data_lake.is_cached(url):
        return
        
    async with semaphore:
        try:
            # We enforce a small sleep to prevent socket exhaustion 
            # and to respect the target server's routing limits.
            await asyncio.sleep(0.2) 
            
            resp = await session.get(url, impersonate="chrome110", timeout=20)
            data_lake.save(url, domain, resp.text, resp.status_code)
            
            if resp.status_code == 200:
                logging.info(f"[+] 200 OK: {url}")
            else:
                logging.warning(f"[!] HTTP {resp.status_code}: {url}")
                
        except Exception as e:
            logging.error(f"[-] Timeout/Error {url}")
            # We save the failure state so we don't infinitely retry broken links
            data_lake.save(url, domain, "", 0) 

async def main():
    print("=== STAGE 3: DATA INGESTION (DATA LAKE) ===")
    
    if not os.path.exists("url_queue.txt"):
        print("[!] url_queue.txt not found. Did Stage 2 finish?")
        return

    with open("url_queue.txt", "r") as f:
        urls = [line.strip() for line in f.readlines() if line.strip()]
        
    print(f"[*] Found {len(urls)} URLs. Commencing async ingestion...")
    
    lake = DataLake()
    
    # 15 concurrent connections provides a strong balance between speed 
    # and avoiding automated DDoS trigger bans.
    semaphore = asyncio.Semaphore(15) 
    
    async with requests.AsyncSession() as session:
        tasks = [fetch_url(session, url, lake, semaphore) for url in urls]
        await asyncio.gather(*tasks)
        
    # Validation Metric
    with sqlite3.connect("raw_html_lake.sqlite") as conn:
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM raw_pages WHERE status_code = 200")
        success_count = c.fetchone()[0]
        c.execute("SELECT COUNT(*) FROM raw_pages WHERE status_code != 200")
        fail_count = c.fetchone()[0]
        
    print(f"\n[+] Stage 3 Complete.")
    print(f"    -> {success_count} Pages successfully cached (HTTP 200).")
    print(f"    -> {fail_count} Pages failed or returned non-200.")

if __name__ == "__main__":
    asyncio.run(main())
