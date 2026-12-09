import asyncio
import logging
from typing import Any, Optional, Set
import xml.etree.ElementTree as ET
from urllib.parse import urlparse, urljoin

try:
    from curl_cffi import requests  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dep for live TLS spoofing
    requests = None

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class ArmoredXMLSpider:
    """
    The Armored Spider: Exploits standard CMS XML Sitemaps while spoofing
    the TLS and HTTP/2 fingerprints of a legitimate Chrome browser to bypass WAFs.
    """

    def __init__(self, max_concurrent: int = 5, max_depth: int = 10):
        self.max_concurrent = max_concurrent
        self.max_depth = max_depth
        # XML Namespace commonly used in Sitemaps
        self.ns = {'sm': 'http://www.sitemaps.org/schemas/sitemap/0.9'}
        self.semaphore = asyncio.Semaphore(max_concurrent)

    async def _fetch_xml(self, session: Any, url: str) -> str:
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

    def _find_child_nodes(self, root: ET.Element, local_name: str):
        nodes = root.findall(f"sm:{local_name}", self.ns)
        if not nodes:
            nodes = root.findall(f"{{http://www.sitemaps.org/schemas/sitemap/0.9}}{local_name}")
        if not nodes:
            nodes = root.findall(local_name)
        return nodes

    def _find_loc(self, node: ET.Element) -> Optional[ET.Element]:
        for query in (
            ("sm:loc", self.ns),
            ("{http://www.sitemaps.org/schemas/sitemap/0.9}loc", None),
            ("loc", None),
        ):
            found = node.find(query[0], query[1]) if query[1] else node.find(query[0])
            if found is not None:
                return found
        return None

    async def _parse_sitemap(
        self,
        session: Any,
        url: str,
        discovered_urls: Set[str],
        visited: Optional[Set[str]] = None,
        depth: int = 0,
    ) -> None:
        if visited is None:
            visited = set()

        normalized_url = url.strip()
        if not normalized_url:
            return
        if normalized_url in visited:
            logging.debug(f"[*] Skipping already-visited sitemap (cycle guard): {normalized_url}")
            return
        if depth > self.max_depth:
            logging.warning(
                f"[!] Max sitemap recursion depth ({self.max_depth}) reached at {normalized_url}; stopping."
            )
            return

        # Mark visited before awaiting network I/O to prevent concurrent duplicate/cyclic recursion
        visited.add(normalized_url)

        xml_content = await self._fetch_xml(session, normalized_url)
        if not xml_content:
            return

        try:
            root = ET.fromstring(xml_content)

            # 1. Handle Sitemap Indexes
            if root.tag.endswith('sitemapindex'):
                logging.info(f"[+] Discovered Sitemap Index at {normalized_url}")
                tasks = []
                for sitemap in self._find_child_nodes(root, 'sitemap'):
                    loc = self._find_loc(sitemap)
                    if loc is not None and loc.text:
                        child_url = loc.text.strip()
                        if child_url and child_url not in visited:
                            tasks.append(
                                self._parse_sitemap(
                                    session,
                                    child_url,
                                    discovered_urls,
                                    visited=visited,
                                    depth=depth + 1,
                                )
                            )
                if tasks:
                    await asyncio.gather(*tasks)

            # 2. Handle standard URL Sets
            elif root.tag.endswith('urlset'):
                urls_found = 0
                for url_node in self._find_child_nodes(root, 'url'):
                    loc = self._find_loc(url_node)
                    if loc is not None and loc.text:
                        candidate = loc.text.strip()
                        text_url = candidate.lower()
                        if not any(
                            noise in text_url
                            for noise in ('/tag/', '/category/', '/author/', '/authors/', '/page/')
                        ):
                            discovered_urls.add(candidate)
                            urls_found += 1
                if urls_found > 0:
                    logging.info(f"[+] Extracted {urls_found} clean URLs from {normalized_url}")

        except ET.ParseError:
            logging.error(f"[!] Failed to parse XML from {normalized_url}. Malformed response.")

    async def crawl_domain(self, base_domain: str, session: Any = None) -> list:
        # We bypass robots.txt parsing because urllib's native parser doesn't use curl_cffi
        # and will trigger the WAF. We go straight for the jugular.
        seed_sitemaps = [
            urljoin(base_domain, "sitemap.xml"),
            urljoin(base_domain, "sitemap_index.xml"),
        ]

        discovered_urls: Set[str] = set()
        visited: Set[str] = set()

        async def _run(active_session: Any) -> None:
            tasks = [
                self._parse_sitemap(
                    active_session,
                    sitemap,
                    discovered_urls,
                    visited=visited,
                    depth=0,
                )
                for sitemap in seed_sitemaps
            ]
            await asyncio.gather(*tasks)

        if session is not None:
            await _run(session)
        else:
            if requests is None:
                raise RuntimeError("curl_cffi is required when no session is provided.")
            async with requests.AsyncSession() as own_session:
                await _run(own_session)

        logging.info(f"=== Domain {base_domain} Crawl Complete ===")
        logging.info(f"Total Unique Target URLs Extracted: {len(discovered_urls)}")
        return list(discovered_urls)


if __name__ == "__main__":
    # Test Execution
    spider = ArmoredXMLSpider()
    target_domain = "https://theparisreview.org"

    urls = asyncio.run(spider.crawl_domain(target_domain))

    # Write the queue to disk for the Extraction Harness
    with open("url_queue.txt", "w", encoding="utf-8") as f:
        for url in urls:
            f.write(url + "\n")
    print(f"[*] Wrote {len(urls)} target URLs to url_queue.txt")

