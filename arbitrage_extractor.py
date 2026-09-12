import requests
import json
from bs4 import BeautifulSoup
import time

def extract_time_travel_cdx(url, limit=5):
    """
    Hits the undocumented Internet Archive CDX API to pull the 
    historical chronological footprint of a URL for free.
    """
    print(f"[*] Querying Wayback CDX API for: {url}")
    # We filter for HTTP 200 responses to ensure we only get valid captures
    cdx_url = f"http://web.archive.org/cdx/search/cdx?url={url}&output=json&filter=statuscode:200&limit={limit}"
    
    headers = {'User-Agent': 'ArbitrageBot/1.0'}
    
    try:
        resp = requests.get(cdx_url, headers=headers)
        if resp.status_code == 200:
            data = resp.json()
            if len(data) > 1:
                print(f"[+] Successfully extracted {len(data)-1} historical timestamps.")
                # data[0] is the header row
                for row in data[1:]:
                    timestamp = row[1]
                    archive_url = f"https://web.archive.org/web/{timestamp}/{url}"
                    print(f"    -> Snapshot ({timestamp[:4]}-{timestamp[4:6]}-{timestamp[6:8]}): {archive_url}")
                return data
            else:
                print("[-] No historical snapshots found.")
    except Exception as e:
        print(f"[!] CDX API Error: {e}")
    return None

def extract_json_ld(html_content):
    """
    The SEO Trojan Horse: Rips the structured JSON-LD out of the DOM,
    bypassing the need for Bayesian visual extraction entirely.
    """
    soup = BeautifulSoup(html_content, 'html.parser')
    scripts = soup.find_all('script', type='application/ld+json')
    
    extracted_entities = []
    for script in scripts:
        if script.string:
            try:
                # Marketers format this perfectly for us
                data = json.loads(script.string)
                extracted_entities.append(data)
            except json.JSONDecodeError:
                continue
                
    return extracted_entities

if __name__ == "__main__":
    print("=== ARBITRAGE EXPLOIT: ENACTING PLAN ===\n")
    
    # 1. Test CDX Time Travel on a known target
    target_author_page = "theparisreview.org/authors/2026/zadie-smith"
    extract_time_travel_cdx(target_author_page, limit=3)
    
    # 2. Test JSON-LD Extraction on a mock DOM
    print("\n[*] Simulating JSON-LD payload extraction...")
    mock_html = """
    <html>
        <head>
            <script type="application/ld+json">
            {
              "@context": "https://schema.org",
              "@type": "Article",
              "headline": "White Teeth (Excerpt)",
              "datePublished": "2021-09-14T10:00:00Z",
              "author": {
                "@type": "Person",
                "name": "Zadie Smith",
                "description": "Zadie Smith is a British novelist, essayist, and short-story writer."
              }
            }
            </script>
        </head>
        <body>
            <div class="messy-unstructured-bio">This is what we would have had to parse using Bayes!</div>
        </body>
    </html>
    """
    
    payloads = extract_json_ld(mock_html)
    if payloads:
        print("[+] Successfully bypassed DOM parsing. Structured SEO data extracted:")
        print(json.dumps(payloads, indent=2))

