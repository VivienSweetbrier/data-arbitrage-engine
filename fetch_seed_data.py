import requests
import sqlite3
import json
import os
import re
import sys

_WIKIDATA_QID_RE = re.compile(r"Q\d+")


def is_valid_author_label(label) -> bool:
    """
    Returns True for real human author labels while rejecting untranslated
    Wikidata Q-IDs (e.g. 'Q12345') and URI strings, preserving legitimate
    names starting with 'Q' (e.g. 'Quentin Crisp', 'Qiu Miaojin').
    """
    if not label or not isinstance(label, str):
        return False
    cleaned = label.strip()
    if not cleaned:
        return False
    if _WIKIDATA_QID_RE.fullmatch(cleaned):
        return False
    if "http" in cleaned.lower():
        return False
    return True


def fetch_wikidata_authors(limit=20000):
    """
    Executes a SPARQL query against Wikidata to extract humans whose occupation 
    is 'writer' (Q36180) or any subclass thereof.
    """
    url = 'https://query.wikidata.org/sparql'
    
    # SPARQL query: Get item, require occupation (P106) to be writer (Q36180) or subclass
    query = """
    SELECT ?authorLabel WHERE {
      ?author wdt:P106/wdt:P279* wd:Q36180.
      SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
    }
    LIMIT %d
    """ % limit
    
    headers = {
        # Wikidata requires a User-Agent for programmatic access
        'User-Agent': 'Antigravity/1.0 (ArbitrageBot; contact: user@localhost)',
        'Accept': 'application/json'
    }
    
    print(f"[*] Executing SPARQL query for {limit} authors...")
    try:
        response = requests.get(url, params={'query': query}, headers=headers)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        print(f"[!] Error hitting Wikidata API: {e}")
        sys.exit(1)
    
    authors = set()
    for item in data['results']['bindings']:
        label = item.get('authorLabel', {}).get('value')
        # Filter out empty values, URI strings, and untranslated Wikidata Q-IDs (Q12345)
        if is_valid_author_label(label):
            authors.add(label.strip())
            
    return list(authors)

def build_db(authors, db_path='known_authors_db.sqlite'):
    """
    Initializes the SQLite database that will act as the 'Prior' for our Bayesian Engine.
    """
    print(f"[*] Saving {len(authors)} unique authors to {db_path}...")
    with sqlite3.connect(db_path) as conn:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS authors (
                name TEXT PRIMARY KEY,
                source TEXT
            )
        ''')
        
        # We index the name column for incredibly fast exact-match lookups later
        conn.execute('CREATE INDEX IF NOT EXISTS idx_author_name ON authors(name)')
        
        cursor = conn.cursor()
        cursor.executemany(
            'INSERT OR IGNORE INTO authors (name, source) VALUES (?, ?)',
            [(name, 'wikidata') for name in authors]
        )
    print(f"[+] Bootstrapping complete. Database ready at: {os.path.abspath(db_path)}")

if __name__ == '__main__':
    # We'll pull 20,000 authors to start. We can scale this to 500k+ if needed.
    authors = fetch_wikidata_authors(limit=20000)
    build_db(authors)
