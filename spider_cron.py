import asyncio
import random
import sqlite3
import logging
from curl_cffi import requests
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

# ==========================================
# 1. The HTTP Conditional Cache (Fixing the Tsunami)
# ==========================================
class SpiderCache:
    """Stores ETags and Last-Modified headers to prevent downloading unchanged XML/JSON."""
    def __init__(self, db_path="spider_cache.sqlite"):
        self.db_path = db_path
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS http_cache (
                    endpoint TEXT PRIMARY KEY,
                    etag TEXT,
                    last_modified TEXT
                )
            ''')

    def get_headers(self, endpoint: str) -> dict:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT etag, last_modified FROM http_cache WHERE endpoint = ?", (endpoint,)).fetchone()
        
        headers = {}
        if row:
            if row[0]: headers['If-None-Match'] = row[0]
            if row[1]: headers['If-Modified-Since'] = row[1]
        return headers

    def update_headers(self, endpoint: str, headers: dict):
        etag = headers.get('ETag') or headers.get('etag')
        last_modified = headers.get('Last-Modified') or headers.get('last-modified')
        
        if etag or last_modified:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute('''
                    INSERT INTO http_cache (endpoint, etag, last_modified) 
                    VALUES (?, ?, ?)
                    ON CONFLICT (endpoint) DO UPDATE SET 
                        etag = EXCLUDED.etag, 
                        last_modified = EXCLUDED.last_modified
                ''', (endpoint, etag, last_modified))


# ==========================================
# 2. The Autonomous Loop Engine
# ==========================================
class ContinuousSpider:
    def __init__(self):
        self.cache = SpiderCache()

    async def run_dom_canary(self, domain: str, session: requests.AsyncSession) -> bool:
        """
        The DOM Canary (Fixing Silent Failure).
        Fetches a known, historically parsed piece to ensure the magazine hasn't redesigned their site.
        """
        logging.info(f"[{domain}] Executing DOM Canary Check...")
        
        # MOCK PRODUCTION LOGIC:
        # url = get_canary_url_from_db(domain)
        # raw_html = await session.get(url)
        # extracted = ExtractionEngine.try_bayesian_dom(raw_html)
        # if extracted['author'] != known_expected_author: return False
        
        canary_passed = True 
        
        if not canary_passed:
            logging.error(f"[{domain}] CRITICAL: DOM Canary failed! The site CSS/Layout mutated. Halting operations for this domain.")
        else:
            logging.info(f"[{domain}] Canary survived. DOM structure is stable.")
            
        return canary_passed

    async def check_endpoint(self, domain: str, endpoint: str, session: requests.AsyncSession):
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

    async def scheduled_crawl(self, target: dict):
        domain = target["domain"]
        endpoint = target["endpoint"]
        
        async with requests.AsyncSession() as session:
            while True:
                # 1. Canary Check prevents silent failures
                if await self.run_dom_canary(domain, session):
                    
                    # 2. Conditional Request saves API bandwidth
                    await self.check_endpoint(domain, endpoint, session)
                
                # 3. Temporal Jitter (Fixing Behavioral Bans)
                # Instead of running exactly every 24 hours (86400s), we run every 20-28 hours.
                base_wait = 24 * 60 * 60
                jitter = random.uniform(-4 * 60 * 60, 4 * 60 * 60)
                next_run = base_wait + jitter
                
                # For testing purposes, we override the wait time to 3 seconds
                # Remove this in production!
                next_run = 3 
                
                logging.info(f"[{domain}] Crawl complete. Sleeping for {next_run:.2f} seconds (Jitter applied).")
                await asyncio.sleep(next_run)

async def main():
    print("=== DEPLOYING CONTINUOUS AUTONOMOUS SPIDER ===\n")
    
    # We load our profiles generated in Stage 1
    targets = [
        {"domain": "theparisreview.org", "endpoint": "https://theparisreview.org/sitemap.xml"},
        {"domain": "kenyonreview.org", "endpoint": "https://kenyonreview.org/wp-json/wp/v2/posts?per_page=1"}
    ]
    
    spider = ContinuousSpider()
    tasks = [spider.scheduled_crawl(t) for t in targets]
    
    # We run this in a background event loop infinitely
    print("[*] Initiating infinite jitter-scheduled crawl loop...\n")
    await asyncio.gather(*tasks)

if __name__ == "__main__":
    import asyncio
    
    # We run the loop gracefully, catching KeyboardInterrupt to allow the user to kill it easily during testing.
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[+] Spider safely terminated by user.")
