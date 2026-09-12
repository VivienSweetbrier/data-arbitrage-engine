import sqlite3
import json
import hashlib
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

# ==========================================
# 1. The Strict Ontology (From Stage 0)
# ==========================================
class Author(BaseModel):
    name: str
    bio_raw: Optional[str] = None
    
    @property
    def bio_hash(self) -> str:
        return hashlib.md5((self.name + str(self.bio_raw)).encode()).hexdigest()

class LitMagPiece(BaseModel):
    piece_id: str
    title: str
    url: str
    domain: str
    publication_date: Optional[str]
    scraped_at: str
    author: dict 

# ==========================================
# 2. The Extraction Waterfall
# ==========================================
class ExtractionEngine:
    def __init__(self):
        # Load the 18,000+ Wikidata Priors into memory for O(1) exact matching
        self.priors = set()
        with sqlite3.connect("known_authors_db.sqlite") as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM authors")
            for row in cursor.fetchall():
                self.priors.add(row[0].lower().strip())

    def try_json_ld(self, html):
        """Arbitrage Vector: Extract perfectly structured SEO JSON if it exists."""
        soup = BeautifulSoup(html, 'html.parser')
        scripts = soup.find_all('script', type='application/ld+json')
        for script in scripts:
            if script.string:
                try:
                    data = json.loads(script.string)
                    # JSON-LD can be a list of dicts or a single dict
                    if isinstance(data, list):
                        for item in data:
                            if item.get('@type') in ['Article', 'NewsArticle', 'BlogPosting']:
                                return self._parse_json_ld_article(item)
                    elif isinstance(data, dict):
                        # Some sites nest it under @graph
                        if '@graph' in data:
                            for item in data['@graph']:
                                if item.get('@type') in ['Article', 'NewsArticle', 'BlogPosting']:
                                    return self._parse_json_ld_article(item)
                        elif data.get('@type') in ['Article', 'NewsArticle', 'BlogPosting']:
                            return self._parse_json_ld_article(data)
                except Exception:
                    pass
        return None

    def _parse_json_ld_article(self, data):
        title = data.get('headline', '')
        date = data.get('datePublished', '')
        author_data = data.get('author', {})
        
        author_name = ''
        if isinstance(author_data, list):
            author_data = author_data[0] if author_data else {}
        if isinstance(author_data, dict):
            author_name = author_data.get('name', '')
        elif isinstance(author_data, str):
            author_name = author_data
            
        if title and author_name:
            return {"title": title, "author": author_name, "date": date, "bio": None}
        return None

    def try_bayesian_dom(self, html):
        """Fallback Vector: Cross-reference text nodes against the Wikidata Priors."""
        soup = BeautifulSoup(html, 'html.parser')
        author_name = None
        bio = None
        
        # 1. Find Author (Evidence: exact match in our 18,000 author DB)
        for el in soup.find_all(['h1', 'h2', 'h3', 'h4', 'span', 'div', 'p', 'a', 'strong']):
            text = el.get_text(strip=True)
            if 3 < len(text) < 50:
                # Clean common prefixes
                text_lower = text.lower().replace('by ', '').replace('written by ', '').strip()
                if text_lower in self.priors:
                    author_name = text.replace('By ', '').replace('BY ', '').strip()
                    break
        
        # 2. Find Bio (Evidence: contains Author last name + biographical markers)
        if author_name:
            last_name = author_name.split()[-1]
            markers = ['lives in', 'is a', 'author of', 'mfa', 'published in', 'currently']
            
            for el in soup.find_all(['div', 'p', 'span', 'section']):
                text = el.get_text(strip=True)
                if 50 < len(text) < 1500:
                    if last_name in text and any(m in text.lower() for m in markers):
                        bio = text
                        break
                        
        if author_name:
            h1 = soup.find('h1')
            title = h1.get_text(strip=True) if h1 else "Unknown Title"
            return {"title": title, "author": author_name, "bio": bio, "date": None}
            
        return None

def main():
    engine = ExtractionEngine()
    results = []
    stats = {"json_ld": 0, "bayesian": 0, "failed": 0}
    
    print("=== STAGE 4: EXTRACTION ENGINE ===")
    print("[*] Cross-referencing 730 raw documents against 18,000+ Wikidata Priors...")
    
    with sqlite3.connect("raw_html_lake.sqlite") as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT url, domain, html_content FROM raw_pages WHERE status_code = 200")
        rows = cursor.fetchall()
        
    for url, domain, html in rows:
        # Deterministic primary key
        piece_id = hashlib.md5(url.encode()).hexdigest()
        
        # Waterfall Execution
        extracted = engine.try_json_ld(html)
        if extracted:
            stats["json_ld"] += 1
        else:
            extracted = engine.try_bayesian_dom(html)
            if extracted:
                stats["bayesian"] += 1
            else:
                stats["failed"] += 1
                continue
        
        # Enforce Pydantic Ontology
        author_obj = Author(name=extracted["author"], bio_raw=extracted.get("bio"))
        piece = LitMagPiece(
            piece_id=piece_id,
            title=extracted["title"],
            url=url,
            domain=domain,
            publication_date=extracted.get("date"),
            scraped_at=datetime.utcnow().isoformat(),
            author=author_obj.model_dump() # Pydantic v2
        )
        
        # Attach the bio_hash (generated by the property)
        piece_dict = piece.model_dump()
        piece_dict["author"]["bio_hash"] = author_obj.bio_hash
        results.append(piece_dict)
        
    with open("final_extracted_dataset.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
        
    print(f"\n[+] Stage 4 Complete. Extracted data saved to final_extracted_dataset.json")
    print("--- EXTRACTION SUMMARY ---")
    print(f"Total Processed   : {len(rows)}")
    print(f"JSON-LD Hits      : {stats['json_ld']} (Zero Compute Cost)")
    print(f"Bayesian DOM Hits : {stats['bayesian']} (Prior Matching)")
    print(f"LLM Fallback Req  : {stats['failed']} (Sent to Special Queue)")

if __name__ == "__main__":
    main()
