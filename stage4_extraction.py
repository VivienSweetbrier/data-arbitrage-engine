import sqlite3
import json
import hashlib
import html as html_lib
import re
from urllib.parse import urlparse
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from datetime import datetime, timezone
import logging

from bayesian_dom_mapper import (
    BayesianMapper,
    LitMagHarvester,
    build_element_selectors,
    is_boilerplate_element,
    normalize_whitespace,
    parse_html,
    strip_byline_prefix,
)

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

BIO_HASH_DELIMITER = "\x1f"

_ARTICLE_TYPES = frozenset({
    "Article",
    "NewsArticle",
    "BlogPosting",
    "ReportageNewsArticle",
    "ScholarlyArticle",
})

_PLACEHOLDER_EXACT = frozenset({
    "our readers",
    "the editors",
    "editors",
    "editor",
    "staff",
    "admin",
    "administrator",
    "guest",
    "anonymous",
    "unknown",
    "contributor",
    "electric lit",
    "electric literature",
})

_PLACEHOLDER_KEYWORD_RE = re.compile(
    r"\b(?:intern|interns|assistant\d*|editorial|editors?|staff|admin\d*|"
    r"administrator|webmaster|moderator|uploader|readers|team|desk)\b",
    re.I,
)

_BIO_HINT_RE = re.compile(r"(?:bio|author|contributor|about|writer)", re.I)


def compute_bio_hash(name: str, bio_raw: Optional[str] = None) -> str:
    """
    Computes a deterministic MD5 hash with an unambiguous ASCII unit-separator
    delimiter so (name='A', bio='BC') never collides with (name='AB', bio='C').
    """
    payload = f"{name.strip()}{BIO_HASH_DELIMITER}{(bio_raw or '').strip()}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def is_placeholder_author(name: Optional[str]) -> bool:
    """
    Filters WordPress intern/CMS uploader placeholders (e.g. 'Intern Electric Lit',
    'EL Assistant2', 'Our Readers', and lowercase single-word uploader handles
    such as 'shlagha', 'joshua', 'sydney').
    """
    if not name or not isinstance(name, str):
        return True
    cleaned = strip_byline_prefix(name)
    if len(cleaned) < 2:
        return True

    low = cleaned.lower()
    if low in _PLACEHOLDER_EXACT:
        return True
    if _PLACEHOLDER_KEYWORD_RE.search(low):
        return True

    # Reject single-token lowercase uploader handles (e.g. 'shlagha', 'joshua')
    # or single tokens containing digits/underscores (e.g. 'assistant2', 'el_user1').
    if " " not in cleaned:
        if cleaned == low:
            return True
        if any(ch.isdigit() or ch == "_" for ch in cleaned):
            return True

    return False


def _normalize_url_parts(url: Optional[str]) -> Tuple[str, str, str]:
    """Returns (netloc_lower, normalized_path_lower, last_slug_lower)."""
    if not url or not isinstance(url, str):
        return ("", "", "")
    parsed = urlparse(url.strip())
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parsed.path.strip("/").lower()
    slug = path.split("/")[-1] if path else ""
    return (netloc, path, slug)


def _node_types(node: Dict[str, Any]) -> Set[str]:
    raw_type = node.get("@type")
    if isinstance(raw_type, str):
        return {raw_type}
    if isinstance(raw_type, list):
        return {str(t) for t in raw_type if isinstance(t, str)}
    return set()


def _is_in_main_content(el: Any) -> bool:
    curr = el
    while curr is not None:
        tag = getattr(curr, "name", None)
        if not tag or tag == "[document]":
            break
        if tag.lower() in {"article", "main"}:
            return True
        curr = getattr(curr, "parent", None)
    return False


def _element_class_id_str(el: Any) -> str:
    attrs = getattr(el, "attrs", None) or {}
    el_id = str(attrs.get("id", ""))
    classes = attrs.get("class", [])
    if isinstance(classes, str):
        classes = classes.split()
    return " ".join([el_id] + [str(c) for c in classes]).strip()


# ==========================================
# 1. The Strict Ontology (From Stage 0)
# ==========================================
class Author(BaseModel):
    name: str
    bio_raw: Optional[str] = None

    @property
    def bio_hash(self) -> str:
        return compute_bio_hash(self.name, self.bio_raw)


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
    def __init__(
        self,
        db_path: str = "known_authors_db.sqlite",
        priors: Optional[Set[str]] = None,
        domain_selectors: Optional[Dict[str, str]] = None,
    ):
        self.mapper = BayesianMapper()
        self.domain_selectors: Dict[str, str] = dict(domain_selectors or {})
        self.priors: Set[str] = set()

        if priors is not None:
            self.priors = {strip_byline_prefix(p).lower() for p in priors if p}
        else:
            # Load the 18,000+ Wikidata Priors into memory for O(1) exact matching
            with sqlite3.connect(db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT name FROM authors")
                for row in cursor.fetchall():
                    if row and row[0]:
                        self.priors.add(row[0].lower().strip())

    def learn_domain_selector(self, domain: str, html_samples: Sequence[str]) -> Optional[str]:
        """
        Uses LitMagHarvester + BayesianMapper to infer and cache a high-posterior
        author CSS selector across multiple pages from a domain.
        """
        harvester = LitMagHarvester(known_authors_db=self.priors)
        harvester.mapper = self.mapper
        selector = harvester.evaluate_domain(html_samples)
        if selector:
            self.domain_selectors[domain] = selector
        return selector

    def extract_document(
        self,
        html: str,
        url: Optional[str] = None,
        domain: Optional[str] = None,
    ) -> Tuple[Optional[dict], str]:
        """
        Parses HTML ONCE per document and runs the JSON-LD -> Bayesian DOM waterfall.
        Returns (extracted_dict_or_none, strategy_name).
        """
        soup = parse_html(html)
        extracted = self.try_json_ld(html, url=url, soup=soup)
        if extracted:
            return extracted, "json_ld"

        extracted = self.try_bayesian_dom(html, soup=soup, domain=domain)
        if extracted:
            return extracted, "bayesian"

        return None, "failed"

    def try_json_ld(
        self,
        html: str,
        url: Optional[str] = None,
        soup: Any = None,
    ) -> Optional[dict]:
        """
        Arbitrage Vector: Extract structured SEO JSON-LD while unescaping HTML
        entities, filtering WordPress intern/uploader placeholders, preferring the
        article matching the page URL/slug, and extracting author bio (from JSON-LD
        author.description or falling through to DOM bio extraction).
        """
        if soup is None:
            soup = parse_html(html)

        scripts = soup.find_all("script", type="application/ld+json")
        article_nodes: List[Dict[str, Any]] = []
        persons_by_id: Dict[str, Dict[str, Any]] = {}

        def _collect_nodes(obj: Any) -> None:
            if isinstance(obj, list):
                for entry in obj:
                    _collect_nodes(entry)
                return
            if not isinstance(obj, dict):
                return

            types = _node_types(obj)
            if "Person" in types and isinstance(obj.get("@id"), str):
                persons_by_id[obj["@id"]] = obj
            if types & _ARTICLE_TYPES:
                article_nodes.append(obj)

            graph = obj.get("@graph")
            if isinstance(graph, list):
                _collect_nodes(graph)

        for script in scripts:
            raw_json = script.string if script.string is not None else script.get_text()
            if not raw_json or not raw_json.strip():
                continue
            try:
                data = json.loads(raw_json)
                _collect_nodes(data)
            except Exception:
                continue

        if not article_nodes:
            return None

        page_netloc, page_path, page_slug = _normalize_url_parts(url)
        scored_candidates: List[Tuple[int, int, int, dict]] = []

        for idx, node in enumerate(article_nodes):
            parsed = self._parse_json_ld_article(node, persons_by_id=persons_by_id)
            if not parsed:
                continue

            url_score = self._score_json_ld_url_match(
                node,
                page_netloc=page_netloc,
                page_path=page_path,
                page_slug=page_slug,
            )
            has_bio = 1 if parsed.get("bio") else 0
            scored_candidates.append((url_score, has_bio, -idx, parsed))

        if not scored_candidates:
            return None

        scored_candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        winner = scored_candidates[0][3]

        # Fall through to DOM bio extraction if JSON-LD did not include author.description
        if not winner.get("bio"):
            winner["bio"] = self._extract_bio_from_dom(soup, winner["author"])

        return winner

    @staticmethod
    def _extract_article_urls(node: Dict[str, Any]) -> List[str]:
        urls: List[str] = []
        for key in ("url", "@id"):
            val = node.get(key)
            if isinstance(val, str) and val.strip():
                urls.append(val.strip())
        mep = node.get("mainEntityOfPage")
        if isinstance(mep, str) and mep.strip():
            urls.append(mep.strip())
        elif isinstance(mep, dict):
            for key in ("@id", "url"):
                val = mep.get(key)
                if isinstance(val, str) and val.strip():
                    urls.append(val.strip())
        return urls

    @classmethod
    def _score_json_ld_url_match(
        cls,
        node: Dict[str, Any],
        *,
        page_netloc: str,
        page_path: str,
        page_slug: str,
    ) -> int:
        if not page_path and not page_slug:
            return 1

        article_urls = cls._extract_article_urls(node)
        if not article_urls:
            return 1

        best = 0
        for candidate_url in article_urls:
            c_netloc, c_path, c_slug = _normalize_url_parts(candidate_url)
            if page_path and c_path == page_path and (not page_netloc or not c_netloc or c_netloc == page_netloc):
                best = max(best, 3)
            elif page_slug and c_slug and c_slug == page_slug:
                best = max(best, 2)
            elif page_slug and c_path and page_slug in c_path.split("/"):
                best = max(best, 2)
        return best

    def _parse_json_ld_article(
        self,
        data: Dict[str, Any],
        persons_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Optional[dict]:
        raw_title = data.get("headline") or data.get("name") or ""
        title = normalize_whitespace(str(raw_title))
        date = data.get("datePublished", "")
        if isinstance(date, str):
            date = html_lib.unescape(date).strip()
        else:
            date = ""

        author_field = data.get("author")
        author_entries = author_field if isinstance(author_field, list) else ([author_field] if author_field else [])

        author_name = ""
        author_bio: Optional[str] = None

        for entry in author_entries:
            resolved = entry
            if isinstance(entry, dict) and not entry.get("name") and isinstance(entry.get("@id"), str):
                if persons_by_id and entry["@id"] in persons_by_id:
                    resolved = persons_by_id[entry["@id"]]

            candidate_name = ""
            candidate_bio: Optional[str] = None
            if isinstance(resolved, dict):
                candidate_name = strip_byline_prefix(str(resolved.get("name") or ""))
                raw_desc = resolved.get("description")
                if isinstance(raw_desc, str) and raw_desc.strip():
                    candidate_bio = normalize_whitespace(raw_desc)
            elif isinstance(resolved, str):
                candidate_name = strip_byline_prefix(resolved)

            if candidate_name and not is_placeholder_author(candidate_name):
                author_name = candidate_name
                author_bio = candidate_bio
                break

        if title and author_name:
            return {
                "title": title,
                "author": author_name,
                "date": date,
                "bio": author_bio,
            }
        return None

    def _extract_bio_from_dom(self, soup: Any, author_name: str) -> Optional[str]:
        """
        Extracts author bio preferring innermost leaf <p>/<div>/<span> blocks while
        strictly excluding <nav>/<header>/<footer> and boilerplate chrome.
        """
        if not author_name:
            return None

        matches: List[Tuple[Any, str]] = []
        for el in soup.find_all(["p", "div", "span", "section"]):
            if is_boilerplate_element(el):
                continue
            text = normalize_whitespace(el.get_text(" ", strip=True))
            if self.mapper.calculate_bio_evidence(text, author_name):
                matches.append((el, text))

        if not matches:
            return None

        match_ids = {id(el) for el, _ in matches}

        # Filter out outer wrapper elements that contain a more specific matching child
        innermost: List[Tuple[Any, str]] = []
        for el, text in matches:
            has_matching_descendant = any(
                id(desc) in match_ids
                for desc in el.find_all(["p", "div", "span", "section"])
            )
            if not has_matching_descendant:
                innermost.append((el, text))

        candidates = innermost if innermost else matches

        def _bio_rank(item: Tuple[Any, str]) -> Tuple[int, int, int]:
            el, text = item
            hint = 1 if _BIO_HINT_RE.search(_element_class_id_str(el)) else 0
            tag_pref = 2 if getattr(el, "name", "") == "p" else (1 if getattr(el, "name", "") == "div" else 0)
            return (hint, tag_pref, -len(text))

        candidates.sort(key=_bio_rank, reverse=True)
        return candidates[0][1]

    def _extract_title_from_dom(self, soup: Any) -> str:
        for h1 in soup.find_all("h1"):
            if is_boilerplate_element(h1):
                continue
            text = normalize_whitespace(h1.get_text(" ", strip=True))
            if text:
                return text
        h1 = soup.find("h1")
        if h1 is not None:
            text = normalize_whitespace(h1.get_text(" ", strip=True))
            if text:
                return text
        return "Unknown Title"

    def try_bayesian_dom(
        self,
        html: str,
        soup: Any = None,
        domain: Optional[str] = None,
    ) -> Optional[dict]:
        """
        Fallback Vector: Strips boilerplate/nav/header/footer chrome and scores
        candidate CSS selectors via BayesianMapper instead of a raw greedy top-down scan.
        """
        if soup is None:
            soup = parse_html(html)

        author_name: Optional[str] = None

        # 1. If we already learned a high-posterior selector for this domain, try it first
        if domain and domain in self.domain_selectors:
            learned_sel = self.domain_selectors[domain]
            learned_el = soup.select_one(learned_sel)
            if learned_el is not None and not is_boilerplate_element(learned_el):
                cleaned = strip_byline_prefix(learned_el.get_text(" ", strip=True))
                if cleaned and not is_placeholder_author(cleaned):
                    author_name = cleaned

        # 2. Selector-level Bayesian scoring across non-boilerplate DOM elements
        if author_name is None:
            candidate_tags = ["h1", "h2", "h3", "h4", "span", "div", "p", "a", "strong", "em", "address", "cite"]
            all_els = [el for el in soup.find_all(candidate_tags) if not is_boilerplate_element(el)]

            selector_stats: Dict[str, Dict[str, Any]] = {}
            for el in all_els:
                raw_text = normalize_whitespace(el.get_text(" ", strip=True))
                if not (3 < len(raw_text) < 80):
                    continue

                # Prefer leaf/innermost elements when a wrapper has identical text
                has_same_text_child = any(
                    normalize_whitespace(child.get_text(" ", strip=True)) == raw_text
                    for child in el.find_all(candidate_tags)
                )
                if has_same_text_child:
                    continue

                selectors = build_element_selectors(el)
                if not selectors:
                    continue
                primary_sel = selectors[0]

                cleaned = strip_byline_prefix(raw_text)
                in_main = _is_in_main_content(el)
                if primary_sel not in selector_stats:
                    selector_stats[primary_sel] = {
                        "n": 0,
                        "m": 0,
                        "prior": self.mapper.selector_prior(primary_sel, in_main_content=in_main),
                        "matches": [],
                        "is_h1": getattr(el, "name", "") == "h1",
                    }

                selector_stats[primary_sel]["n"] += 1

                if cleaned and 3 < len(cleaned) < 50 and not is_placeholder_author(cleaned):
                    if cleaned.lower() in self.priors:
                        selector_stats[primary_sel]["m"] += 1
                        selector_stats[primary_sel]["matches"].append(cleaned)

            best_score: Tuple[float, int, int] = (-1.0, 0, 0)
            for sel, stats in selector_stats.items():
                if stats["m"] == 0:
                    continue
                posterior = self.mapper.calculate_posterior(
                    n_samples=stats["n"],
                    m_matches=stats["m"],
                    prior=stats["prior"],
                )
                # Penalize bare <h1> matches relative to explicit byline selectors
                non_h1_bonus = 0 if stats["is_h1"] else 1
                rank = (posterior, non_h1_bonus, stats["m"])
                if rank > best_score:
                    best_score = rank
                    author_name = stats["matches"][0]

        if not author_name:
            return None

        bio = self._extract_bio_from_dom(soup, author_name)
        title = self._extract_title_from_dom(soup)
        return {"title": title, "author": author_name, "bio": bio, "date": None}


def main():
    engine = ExtractionEngine()
    results = []
    stats = {"json_ld": 0, "bayesian": 0, "failed": 0}

    print("=== STAGE 4: EXTRACTION ENGINE ===")
    print("[*] Cross-referencing raw documents against Wikidata Priors + BayesianMapper...")

    with sqlite3.connect("raw_html_lake.sqlite") as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT url, domain, html_content FROM raw_pages WHERE status_code = 200")
        rows = cursor.fetchall()

    # Pre-fit domain-level selectors across multi-page samples where available
    samples_by_domain: Dict[str, List[str]] = {}
    for _url, domain, html in rows:
        if domain and html:
            samples_by_domain.setdefault(domain, []).append(html)
    for domain, domain_htmls in samples_by_domain.items():
        if len(domain_htmls) >= 3:
            engine.learn_domain_selector(domain, domain_htmls[:25])

    for url, domain, html in rows:
        # Deterministic primary key
        piece_id = hashlib.md5(url.encode("utf-8")).hexdigest()

        # Single-parse Waterfall Execution
        extracted, strategy = engine.extract_document(html, url=url, domain=domain)
        stats[strategy] += 1
        if not extracted:
            continue

        # Enforce Pydantic Ontology
        author_obj = Author(name=extracted["author"], bio_raw=extracted.get("bio"))
        piece = LitMagPiece(
            piece_id=piece_id,
            title=extracted["title"],
            url=url,
            domain=domain,
            publication_date=extracted.get("date"),
            scraped_at=datetime.now(timezone.utc).isoformat(),
            author=author_obj.model_dump()  # Pydantic v2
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

