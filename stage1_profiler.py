import asyncio
from curl_cffi import requests
import json
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

# Stage 1: The Target Hitlist (20 Literary Magazines)
TARGETS = [
    "https://theparisreview.org",
    "https://www.poetryfoundation.org",
    "https://granta.com",
    "https://agnionline.bu.edu",
    "https://thesunmagazine.org",
    "https://nplusonemag.com",
    "https://bombmagazine.org",
    "https://www.guernicamag.com",
    "https://kenyonreview.org",
    "https://thegeorgiareview.com",
    "https://www.mcsweeneys.net",
    "https://www.vqronline.org",
    "https://www.pshares.org",
    "https://theoffingmag.com",
    "https://electricliterature.com",
    "https://lithub.com",
    "https://therumpus.net",
    "https://www.asymptotejournal.com",
    "https://one-story.com",
    "https://www.narrativemagazine.com"
]

async def profile_domain(session, base_url):
    """
    Probes the domain to see which Arbitrage vectors are open.
    """
    profile = {
        "domain": base_url, 
        "strategy": "bayesian_dom", # Default strategy
        "endpoints": {
            "wp_json": False, 
            "rss_feed": False, 
            "sitemap": False
        },
        "status": "unknown"
    }
    
    try:
        # 1. Probe WordPress REST API (The Open Backend)
        wp_resp = await session.get(f"{base_url}/wp-json/", impersonate="chrome110", timeout=15)
        if wp_resp.status_code == 200 and 'routes' in wp_resp.text:
            profile["endpoints"]["wp_json"] = True
            profile["strategy"] = "wp_rest_api" # Highest priority arbitrage
            
        # 2. Probe RSS Firehose
        rss_resp = await session.get(f"{base_url}/feed/", impersonate="chrome110", timeout=15)
        if rss_resp.status_code == 200 and ('<rss' in rss_resp.text or '<feed' in rss_resp.text):
            profile["endpoints"]["rss_feed"] = True
            if profile["strategy"] == "bayesian_dom":
                profile["strategy"] = "rss_firehose"
                
        # 3. Probe Standard Sitemap
        sm_resp = await session.get(f"{base_url}/sitemap.xml", impersonate="chrome110", timeout=15)
        if sm_resp.status_code == 200 and 'sitemap' in sm_resp.text.lower():
            profile["endpoints"]["sitemap"] = True
            
        profile["status"] = "profiled"
        logging.info(f"[+] {base_url} -> Strategy: {profile['strategy']}")
        
    except Exception as e:
        profile["status"] = f"error: {str(e)}"
        logging.warning(f"[-] {base_url} failed profiling: {str(e)}")
    
    return profile

async def main():
    print("=== STAGE 1: TARGET PROFILING ===")
    print(f"[*] Probing {len(TARGETS)} magazines for backend vulnerabilities...")
    
    async with requests.AsyncSession() as session:
        tasks = [profile_domain(session, url) for url in TARGETS]
        results = await asyncio.gather(*tasks)
        
    output_file = "targets_config.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)
        
    print(f"\n[+] Stage 1 Complete. Config generated at: {output_file}")
    
    # Quick summary of our Arbitrage leverage
    wp_count = sum(1 for r in results if r["strategy"] == "wp_rest_api")
    rss_count = sum(1 for r in results if r["strategy"] == "rss_firehose")
    bayes_count = sum(1 for r in results if r["strategy"] == "bayesian_dom")
    
    print("\n--- ATTACK SURFACE SUMMARY ---")
    print(f"WordPress REST Exploits Available : {wp_count}")
    print(f"RSS Firehose Exploits Available   : {rss_count}")
    print(f"Fallback to Bayesian DOM Required : {bayes_count}")

if __name__ == "__main__":
    asyncio.run(main())
