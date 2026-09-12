import asyncio
from curl_cffi import requests
import json
import xml.etree.ElementTree as ET
import logging
import gzip
import re

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
LIMIT_PER_DOMAIN = 50

async def extract_wp_urls(session, domain):
    urls = []
    try:
        resp = await session.get(f"{domain}/wp-json/wp/v2/posts?per_page={LIMIT_PER_DOMAIN}", impersonate="chrome110", timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            urls = [item['link'] for item in data if 'link' in item]
            logging.info(f"[WP API] {domain}: Instantly extracted {len(urls)} URLs.")
    except Exception as e:
        logging.error(f"[WP API] {domain} Error: {e}")
    return urls[:LIMIT_PER_DOMAIN]

async def extract_rss_urls(session, domain):
    urls = []
    try:
        resp = await session.get(f"{domain}/feed/", impersonate="chrome110", timeout=15)
        if resp.status_code == 200:
            root = ET.fromstring(resp.text)
            for item in root.findall('.//item'):
                link = item.find('link')
                if link is not None and link.text:
                    urls.append(link.text)
            logging.info(f"[RSS] {domain}: Extracted {len(urls)} URLs.")
    except Exception as e:
        logging.error(f"[RSS] {domain} Error: {e}")
    return urls[:LIMIT_PER_DOMAIN]

async def get_sitemap_urls_from_robots(session, domain):
    """Bypasses urllib to fetch robots.txt safely with curl_cffi, extracting Sitemap declarations."""
    try:
        resp = await session.get(f"{domain}/robots.txt", impersonate="chrome110", timeout=15)
        if resp.status_code == 200:
            # Regex to find 'Sitemap: https://...'
            sitemaps = re.findall(r'(?i)^Sitemap:\s*(.+)$', resp.text, re.MULTILINE)
            return [s.strip() for s in sitemaps]
    except Exception:
        pass
    return []

async def fetch_and_parse_xml(session, url):
    """Fetches XML, automatically handling .gz decompression if needed."""
    try:
        resp = await session.get(url, impersonate="chrome110", timeout=15)
        if resp.status_code == 200:
            content = resp.content
            if url.endswith('.gz'):
                content = gzip.decompress(content)
            return ET.fromstring(content)
    except Exception as e:
        pass
    return None

async def extract_sitemap_urls(session, domain):
    urls = []
    
    # 1. Armored robots.txt interrogation
    sitemap_paths = await get_sitemap_urls_from_robots(session, domain)
    if not sitemap_paths:
        sitemap_paths = [f"{domain}/sitemap.xml", f"{domain}/sitemap_index.xml", f"{domain}/sitemap.xml.gz"]

    # 2. Parse Sitemaps (Handling GZIP and Indexes)
    for path in sitemap_paths:
        if len(urls) >= LIMIT_PER_DOMAIN:
            break
            
        root = await fetch_and_parse_xml(session, path)
        if root is not None:
            # Handle Sitemap Indexes (Sitemaps pointing to Sitemaps)
            if root.tag.endswith('sitemapindex'):
                for sitemap in root.findall('.//{http://www.sitemaps.org/schemas/sitemap/0.9}loc'):
                    if sitemap.text and len(urls) < LIMIT_PER_DOMAIN:
                        sub_root = await fetch_and_parse_xml(session, sitemap.text)
                        if sub_root is not None:
                            for loc in sub_root.findall('.//{http://www.sitemaps.org/schemas/sitemap/0.9}loc'):
                                if loc.text and not any(n in loc.text.lower() for n in ['/author/', '/category/', '/tag/', '/product/']):
                                    urls.append(loc.text)
                                    if len(urls) >= LIMIT_PER_DOMAIN: break
            
            # Handle standard URL sets
            elif root.tag.endswith('urlset'):
                for loc in root.findall('.//{http://www.sitemaps.org/schemas/sitemap/0.9}loc'):
                    if loc.text and not any(n in loc.text.lower() for n in ['/author/', '/category/', '/tag/', '/product/']):
                        urls.append(loc.text)
                        if len(urls) >= LIMIT_PER_DOMAIN: break
                        
    logging.info(f"[Sitemap] {domain}: Extracted {len(urls)} URLs via XML/GZIP.")
    return urls[:LIMIT_PER_DOMAIN]

async def main():
    print("=== STAGE 2: DISCOVERY ENGINE (PATCHED) ===")
    with open("targets_config.json", "r") as f:
        targets = json.load(f)
        
    all_urls = []
    async with requests.AsyncSession() as session:
        tasks = []
        for target in targets:
            domain = target["domain"]
            strategy = target["strategy"]
            
            if strategy == "wp_rest_api":
                tasks.append(extract_wp_urls(session, domain))
            elif strategy == "rss_firehose":
                tasks.append(extract_rss_urls(session, domain))
            else:
                tasks.append(extract_sitemap_urls(session, domain))
        
        results = await asyncio.gather(*tasks)
        for res in results:
            all_urls.extend(res)
            
    all_urls = list(set(all_urls))
    
    with open("url_queue.txt", "w") as f:
        for u in all_urls:
            f.write(f"{u}\n")
            
    print(f"\n[+] Stage 2 Complete. {len(all_urls)} target URLs written to url_queue.txt")

if __name__ == "__main__":
    asyncio.run(main())
