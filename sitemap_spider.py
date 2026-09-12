import asyncio
from curl_cffi import requests
import xml.etree.ElementTree as ET
from urllib.parse import urlparse, urljoin
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class ArmoredXMLSpider:
    """
    The Armored Spider: Exploits standard CMS XML Sitemaps while spoofing 
    the TLS and HTTP/2 fingerprints of a legitimate Chrome browser to bypass WAFs.
    """
    def __init__(self, max_concurrent: int = 5):
        self.max_concurrent = max_concurrent
        # XML Namespace commonly used in Sitemaps
        self.ns = {'sm': 'http://www.sitemaps.org/schemas/sitemap/0.9'}
        self.semaphore = asyncio.Semaphore(max_concurrent)

    async def _fetch_xml(self, session: requests.AsyncSession, url: str) -> str:
        logging.info(f"[*] Fetching Sitemap (Armored): {url}")
        try:
            async with self.semaphore:
                # The 'impersonate' flag is the arbitrage. It modifies the underlying 
                # C-level cURL library to perfectly mimic Chrome's cryptography.
                response = await session.get(url, impersonate="chrome110", timeout=15)
                
                if response.status_code == 200:
                    return response.text
                logging.warning(f"[!] Server returned {response.status_code} for {url}")
                return ""
        except Exception as e:
            logging.error(f"[!] Error fetching {url}: {str(e)}")
            return ""

    async def _parse_sitemap(self, session: requests.AsyncSession, url: str, discovered_urls: set):
        xml_content = await self._fetch_xml(session, url)
        if not xml_content:
            return

        try:
            root = ET.fromstring(xml_content)
            
            # 1. Handle Sitemap Indexes
            if root.tag.endswith('sitemapindex'):
                logging.info(f"[+] Discovered Sitemap Index at {url}")
                tasks = []
                for sitemap in root.findall('sm:sitemap', self.ns) or root.findall('{http://www.sitemaps.org/schemas/sitemap/0.9}sitemap'):
                    loc = sitemap.find('sm:loc', self.ns) or sitemap.find('{http://www.sitemaps.org/schemas/sitemap/0.9}loc')
                    if loc is not None and loc.text:
                        tasks.append(self._parse_sitemap(session, loc.text, discovered_urls))
                if tasks:
                    await asyncio.gather(*tasks)
                    
            # 2. Handle standard URL Sets
            elif root.tag.endswith('urlset'):
                urls_found = 0
                for url_node in root.findall('sm:url', self.ns) or root.findall('{http://www.sitemaps.org/schemas/sitemap/0.9}url'):
                    loc = url_node.find('sm:loc', self.ns) or url_node.find('{http://www.sitemaps.org/schemas/sitemap/0.9}loc')
                    if loc is not None and loc.text:
                        # Basic noise filter
                        text_url = loc.text.lower()
                        if not any(noise in text_url for noise in ['/tag/', '/category/', '/author/', '/page/']):
                            discovered_urls.add(loc.text)
                            urls_found += 1
                if urls_found > 0:
                    logging.info(f"[+] Extracted {urls_found} clean URLs from {url}")

        except ET.ParseError:
            logging.error(f"[!] Failed to parse XML from {url}. Malformed response.")

    async def crawl_domain(self, base_domain: str) -> list:
        # We bypass robots.txt parsing because urllib's native parser doesn't use curl_cffi
        # and will trigger the WAF. We go straight for the jugular.
        seed_sitemaps = [
            urljoin(base_domain, "sitemap.xml"),
            urljoin(base_domain, "sitemap_index.xml")
        ]
        
        discovered_urls = set()
        
        async with requests.AsyncSession() as session:
            tasks = [self._parse_sitemap(session, sitemap, discovered_urls) for sitemap in seed_sitemaps]
            await asyncio.gather(*tasks)
            
        logging.info(f"=== Domain {base_domain} Crawl Complete ===")
        logging.info(f"Total Unique Target URLs Extracted: {len(discovered_urls)}")
        return list(discovered_urls)

if __name__ == "__main__":
    # Test Execution
    spider = ArmoredXMLSpider()
    target_domain = "https://theparisreview.org"
    
    urls = asyncio.run(spider.crawl_domain(target_domain))
    
    # Write the queue to disk for the Extraction Harness
    with open("url_queue.txt", "w") as f:
        for url in urls:
            f.write(url + "\n")
    print(f"[*] Wrote {len(urls)} target URLs to url_queue.txt")
