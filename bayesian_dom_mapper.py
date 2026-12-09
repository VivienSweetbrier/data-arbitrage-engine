import html as html_lib
from html.parser import HTMLParser
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union
from pydantic import BaseModel

try:
    from scipy.stats import binom as _scipy_binom  # type: ignore
except ImportError:  # pragma: no cover - exercised via fallback tests
    _scipy_binom = None

try:
    from bs4 import BeautifulSoup  # type: ignore
except ImportError:  # pragma: no cover - fallback DOM parser used when bs4 is absent
    BeautifulSoup = None


# ==========================================
# 0. HTML Parsing & Boilerplate Utilities
# ==========================================
_VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
})

BOILERPLATE_TAGS = frozenset({
    "nav", "header", "footer", "aside", "script", "style", "noscript", "svg", "form",
})

BOILERPLATE_CLASS_RE = re.compile(
    r"(?:^|[-_])(nav|navbar|navigation|menu|footer|site-header|site-footer|"
    r"masthead|sidebar|banner|promo|subscribe|newsletter|cookie|breadcrumb|"
    r"related|widget|skip-link|screen-reader|advertisement|ad-slot|topbar)(?:$|[-_])",
    re.I,
)

BYLINE_HINT_RE = re.compile(
    r"(author|byline|contributor|writer|credit)",
    re.I,
)

_CSS_IDENT_RE = re.compile(r"^[A-Za-z_-][A-Za-z0-9_-]*$")
_BYLINE_PREFIX_RE = re.compile(r"^(?:written\s+)?by\s+", re.I)
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_whitespace(text: str) -> str:
    """Unescapes HTML entities and collapses whitespace runs cleanly."""
    if not text:
        return ""
    return _WHITESPACE_RE.sub(" ", html_lib.unescape(text)).strip()


def strip_byline_prefix(text: str) -> str:
    """Removes leading 'By ' or 'Written by ' without corrupting names like 'Shelby'."""
    cleaned = normalize_whitespace(text)
    return _BYLINE_PREFIX_RE.sub("", cleaned).strip()


def is_boilerplate_element(el: Any) -> bool:
    """
    Returns True if the element itself or any ancestor is sitewide chrome
    (nav/header/footer/aside/script/style or boilerplate banner/menu containers).
    """
    curr = el
    while curr is not None:
        tag = getattr(curr, "name", None)
        if not tag or tag == "[document]":
            break
        tag_low = tag.lower()
        if tag_low in BOILERPLATE_TAGS:
            return True

        attrs = getattr(curr, "attrs", None) or {}
        role = str(attrs.get("role", "")).lower()
        if role in {"navigation", "banner", "contentinfo", "complementary", "search"}:
            return True

        el_id = str(attrs.get("id", ""))
        classes = attrs.get("class", [])
        if isinstance(classes, str):
            classes = classes.split()

        # Do not suppress explicit author/bio blocks on non-chrome tags
        class_id_tokens = [el_id] + [str(c) for c in classes]
        joined = " ".join(t for t in class_id_tokens if t)
        if joined and not re.search(r"(?:author|byline|bio)", joined, re.I):
            if any(BOILERPLATE_CLASS_RE.search(tok) for tok in class_id_tokens if tok):
                return True

        curr = getattr(curr, "parent", None)
    return False


class _SimpleNode:
    """Minimal stdlib DOM node compatible with the BeautifulSoup subset used here."""

    def __init__(
        self,
        name: str,
        attrs: Optional[Dict[str, Any]] = None,
        parent: Optional["_SimpleNode"] = None,
    ):
        self.name = name
        self.attrs: Dict[str, Any] = attrs or {}
        self.parent = parent
        self.children: List[Union["_SimpleNode", str]] = []

    def get(self, key: str, default: Any = None) -> Any:
        return self.attrs.get(key, default)

    @property
    def parents(self):
        curr = self.parent
        while curr is not None:
            yield curr
            curr = curr.parent

    def _iter_elements(self):
        for child in self.children:
            if isinstance(child, _SimpleNode):
                yield child
                yield from child._iter_elements()

    @property
    def descendants(self):
        for child in self.children:
            yield child
            if isinstance(child, _SimpleNode):
                yield from child.descendants

    def _iter_text(self):
        for child in self.children:
            if isinstance(child, str):
                yield child
            else:
                yield from child._iter_text()

    def get_text(self, separator: str = "", strip: bool = False) -> str:
        chunks = list(self._iter_text())
        if strip:
            chunks = [c.strip() for c in chunks if c.strip()]
        return separator.join(chunks)

    @property
    def text(self) -> str:
        return self.get_text()

    @property
    def string(self) -> Optional[str]:
        if not self.children:
            return None
        if all(isinstance(c, str) for c in self.children):
            return "".join(c for c in self.children if isinstance(c, str))
        return None

    def decompose(self) -> None:
        if self.parent is not None:
            try:
                self.parent.children.remove(self)
            except ValueError:
                pass
            self.parent = None
        self.children.clear()

    def _matches_filter(
        self,
        names: Optional[Set[str]],
        attrs_filter: Dict[str, Any],
    ) -> bool:
        if names is not None and self.name not in names:
            return False
        for k, expected in attrs_filter.items():
            actual = self.attrs.get(k)
            if expected is True:
                if actual is None:
                    return False
            elif expected is False or expected is None:
                if actual is not None:
                    return False
            elif k == "class":
                actual_list = actual if isinstance(actual, list) else (str(actual).split() if actual else [])
                expected_list = expected if isinstance(expected, (list, tuple, set)) else [str(expected)]
                if not all(e in actual_list for e in expected_list):
                    return False
            else:
                if actual is None:
                    return False
                if isinstance(actual, list):
                    if str(expected) not in actual:
                        return False
                elif str(actual) != str(expected):
                    return False
        return True

    def find_all(
        self,
        name: Optional[Union[str, Iterable[str]]] = None,
        attrs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List["_SimpleNode"]:
        names: Optional[Set[str]] = None
        if isinstance(name, str):
            names = {name.lower()}
        elif name is not None:
            names = {str(n).lower() for n in name}

        merged_attrs: Dict[str, Any] = dict(attrs or {})
        for k, v in kwargs.items():
            attr_name = "class" if k == "class_" else k
            merged_attrs[attr_name] = v

        return [el for el in self._iter_elements() if el._matches_filter(names, merged_attrs)]

    def find(
        self,
        name: Optional[Union[str, Iterable[str]]] = None,
        attrs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Optional["_SimpleNode"]:
        matches = self.find_all(name=name, attrs=attrs, **kwargs)
        return matches[0] if matches else None

    @staticmethod
    def _matches_simple_selector(el: "_SimpleNode", token: str) -> bool:
        token = token.strip()
        if not token or token == "*":
            return True

        attr_checks: List[Tuple[str, Optional[str]]] = []

        def _collect_attr(m: re.Match) -> str:
            attr_name = m.group(1).strip().lower()
            attr_val = m.group(2)
            if attr_val is not None:
                attr_val = attr_val.strip().strip('"').strip("'")
            attr_checks.append((attr_name, attr_val))
            return ""

        rem = re.sub(r"\[([^\]=]+)(?:=([^\]]+))?\]", _collect_attr, token)

        id_val: Optional[str] = None
        classes: List[str] = []
        tag_val: Optional[str] = None

        parts = re.findall(r"([#.][^#.]+|[^#.]+)", rem)
        for part in parts:
            if part.startswith("#"):
                id_val = part[1:]
            elif part.startswith("."):
                classes.append(part[1:])
            else:
                tag_val = part.lower()

        if tag_val and el.name != tag_val:
            return False
        if id_val is not None and el.attrs.get("id") != id_val:
            return False
        if classes:
            el_classes = el.attrs.get("class", [])
            if isinstance(el_classes, str):
                el_classes = el_classes.split()
            if not all(c in el_classes for c in classes):
                return False
        for attr_name, attr_val in attr_checks:
            actual = el.attrs.get(attr_name)
            if actual is None:
                return False
            if attr_val is not None:
                if isinstance(actual, list):
                    if attr_val not in actual:
                        return False
                elif str(actual) != attr_val:
                    return False
        return True

    def _matches_selector_chain(self, el: "_SimpleNode", chain: List[str]) -> bool:
        if not chain or not self._matches_simple_selector(el, chain[-1]):
            return False
        idx = len(chain) - 2
        curr = el
        while idx >= 0:
            if chain[idx] == ">":
                idx -= 1
                if idx < 0:
                    return False
                parent = curr.parent
                if parent is None or parent.name == "[document]":
                    return False
                if not self._matches_simple_selector(parent, chain[idx]):
                    return False
                curr = parent
                idx -= 1
            else:
                target = chain[idx]
                found = None
                p = curr.parent
                while p is not None and p.name != "[document]":
                    if self._matches_simple_selector(p, target):
                        found = p
                        break
                    p = p.parent
                if found is None:
                    return False
                curr = found
                idx -= 1
        return True

    def select(self, selector: str) -> List["_SimpleNode"]:
        results: List["_SimpleNode"] = []
        seen: Set[int] = set()
        for branch in selector.split(","):
            branch = branch.strip()
            if not branch:
                continue
            normalized = re.sub(r"\s*>\s*", " > ", branch)
            chain = [tok for tok in normalized.split() if tok]
            for el in self._iter_elements():
                if id(el) not in seen and self._matches_selector_chain(el, chain):
                    seen.add(id(el))
                    results.append(el)
        return results

    def select_one(self, selector: str) -> Optional["_SimpleNode"]:
        matches = self.select(selector)
        return matches[0] if matches else None


class _SimpleHTMLBuilder(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _SimpleNode("[document]")
        self._stack: List[_SimpleNode] = [self.root]

    @staticmethod
    def _convert_attrs(attrs: List[Tuple[str, Optional[str]]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in attrs:
            key = k.lower()
            if key == "class":
                out["class"] = (v or "").split()
            else:
                out[key] = "" if v is None else v
        return out

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag_low = tag.lower()
        node = _SimpleNode(tag_low, self._convert_attrs(attrs), parent=self._stack[-1])
        self._stack[-1].children.append(node)
        if tag_low not in _VOID_TAGS:
            self._stack.append(node)

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag_low = tag.lower()
        node = _SimpleNode(tag_low, self._convert_attrs(attrs), parent=self._stack[-1])
        self._stack[-1].children.append(node)

    def handle_endtag(self, tag: str) -> None:
        tag_low = tag.lower()
        for idx in range(len(self._stack) - 1, 0, -1):
            if self._stack[idx].name == tag_low:
                del self._stack[idx:]
                break

    def handle_data(self, data: str) -> None:
        if data:
            self._stack[-1].children.append(data)


def parse_html(html: str) -> Any:
    """
    Parses HTML into a DOM tree once, using BeautifulSoup when installed and
    falling back to the stdlib HTMLParser DOM implementation otherwise.
    """
    if BeautifulSoup is not None:
        return BeautifulSoup(html, "html.parser")
    builder = _SimpleHTMLBuilder()
    builder.feed(html or "")
    builder.close()
    return builder.root


def build_element_selectors(el: Any) -> List[str]:
    """Builds candidate CSS selectors for a DOM element in specificity order."""
    tag = getattr(el, "name", None)
    if not tag or tag == "[document]":
        return []
    tag_low = tag.lower()
    attrs = getattr(el, "attrs", None) or {}
    selectors: List[str] = []

    itemprop = str(attrs.get("itemprop", "")).strip()
    if itemprop and _CSS_IDENT_RE.match(itemprop):
        selectors.append(f'{tag_low}[itemprop="{itemprop}"]')

    rel = attrs.get("rel")
    rel_tokens = rel if isinstance(rel, list) else (str(rel).split() if rel else [])
    if "author" in [r.lower() for r in rel_tokens]:
        selectors.append(f'{tag_low}[rel="author"]')

    el_id = str(attrs.get("id", "")).strip()
    if el_id and _CSS_IDENT_RE.match(el_id):
        selectors.append(f"{tag_low}#{el_id}")

    classes = attrs.get("class", [])
    if isinstance(classes, str):
        classes = classes.split()
    valid_classes = [str(c) for c in classes if _CSS_IDENT_RE.match(str(c))]
    if len(valid_classes) >= 2:
        selectors.append(f"{tag_low}.{valid_classes[0]}.{valid_classes[1]}")
    for cls in valid_classes[:2]:
        selectors.append(f"{tag_low}.{cls}")

    if not selectors:
        selectors.append(tag_low)

    # Deduplicate preserving order
    return list(dict.fromkeys(selectors))


def _binom_logpmf(k: int, n: int, p: float, *, use_scipy: bool = True) -> float:
    """
    Log Binomial PMF log P(X = k | n, p) with numerically stable stdlib math.lgamma
    fallback when scipy is unavailable (or disabled for testing).
    """
    if k < 0 or k > n:
        return -math.inf
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    if use_scipy and _scipy_binom is not None:
        return float(_scipy_binom.logpmf(k, n, p))
    log_comb = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    return log_comb + k * math.log(p) + (n - k) * math.log1p(-p)


# ==========================================
# 1. Define our Pydantic Schema
# ==========================================
class Piece(BaseModel):
    title: str
    content: str
    author_name: str
    author_bio: Optional[str] = None
    url: str


# ==========================================
# 2. The Bayesian Judge
# ==========================================
class BayesianMapper:
    def __init__(
        self,
        db_coverage_estimate: float = 0.3,
        false_positive_rate: float = 0.01,
        *,
        use_scipy: bool = True,
    ):
        """
        db_coverage_estimate (p_true): If a tag IS the author tag, what % of those
                                       authors do we expect to already have in our DB?
        false_positive_rate (p_false): If a tag IS NOT the author tag, what is the
                                       chance it accidentally matches a name in our DB?
        """
        self.p_true = db_coverage_estimate
        self.p_false = false_positive_rate
        self.use_scipy = use_scipy

    def calculate_posterior(self, n_samples: int, m_matches: int, prior: float) -> float:
        """
        Calculates P(H | E) in log-space using Binomial log-PMF and numerically
        stable log-sum-exp to prevent IEEE-754 float64 underflow at large N.
        """
        if n_samples <= 0:
            return float(prior)
        if prior <= 0.0:
            return 0.0
        if prior >= 1.0:
            return 1.0

        # log P(E | H) and log P(E | ~H)
        log_lik_true = _binom_logpmf(m_matches, n_samples, self.p_true, use_scipy=self.use_scipy)
        log_lik_false = _binom_logpmf(m_matches, n_samples, self.p_false, use_scipy=self.use_scipy)

        log_num = log_lik_true + math.log(prior)
        log_alt = log_lik_false + math.log1p(-prior)

        if math.isinf(log_num) and math.isinf(log_alt) and log_num < 0 and log_alt < 0:
            return 0.0

        # Numerically stable log-sum-exp:
        # log(exp(a) + exp(b)) = max(a, b) + log(exp(a - m) + exp(b - m))
        max_log = max(log_num, log_alt)
        log_denom = max_log + math.log(
            math.exp(log_num - max_log) + math.exp(log_alt - max_log)
        )
        return float(math.exp(log_num - log_denom))

    def calculate_bio_evidence(self, text: str, known_author_name: str) -> bool:
        """
        Since we don't have a DB of full bios, we use semantic heuristics as our 'Evidence'
        for the Bio field.
        """
        cleaned = normalize_whitespace(text)
        text_lower = cleaned.lower()
        if len(cleaned) < 50 or len(cleaned) > 1500:
            return False

        parts = known_author_name.strip().split()
        if not parts:
            return False
        last_name = parts[-1].lower()

        bio_markers = (
            "lives in",
            "is a",
            "is the",
            "author of",
            "published in",
            "mfa",
            "currently",
            "her work",
            "his work",
            "their work",
            "teaches",
            "novelist",
            "poet",
            "essayist",
            "writer",
        )
        has_marker = any(marker in text_lower for marker in bio_markers)
        has_author_name = bool(re.search(rf"\b{re.escape(last_name)}\b", text_lower))

        return has_marker and has_author_name

    @staticmethod
    def selector_prior(selector: str, *, in_main_content: bool = False) -> float:
        """Assigns an informative prior P(H) for a candidate CSS selector."""
        sel_low = selector.lower()
        if BYLINE_HINT_RE.search(sel_low):
            return 0.8
        if in_main_content:
            return 0.25
        return 0.1


# ==========================================
# 3. The Extraction Pipeline
# ==========================================
class LitMagHarvester:
    DEFAULT_CANDIDATE_SELECTORS = ["h1.title", "div.author-name", "div.bio-text", "p.content"]
    CANDIDATE_TAGS = ("h1", "h2", "h3", "h4", "a", "span", "div", "p", "strong", "em", "address", "cite")

    def __init__(self, known_authors_db: Set[str]):
        self.known_authors = known_authors_db
        self._known_authors_lower = {
            strip_byline_prefix(name).lower() for name in known_authors_db if name
        }
        self.mapper = BayesianMapper()

    def generate_candidate_selectors(self, html: str = "", soup: Any = None) -> List[str]:
        """
        Inspects actual DOM structure (excluding nav/header/footer/boilerplate) to
        produce candidate CSS selectors. Falls back to legacy defaults if HTML is
        empty or yields no candidate elements for backwards compatibility.
        """
        if soup is None:
            if not html or not html.strip():
                return list(self.DEFAULT_CANDIDATE_SELECTORS)
            soup = parse_html(html)

        candidates: List[str] = []
        seen: Set[str] = set()

        for el in soup.find_all(list(self.CANDIDATE_TAGS)):
            if is_boilerplate_element(el):
                continue
            text = normalize_whitespace(el.get_text(" ", strip=True))
            if not text:
                continue
            for sel in build_element_selectors(el):
                if sel not in seen:
                    seen.add(sel)
                    candidates.append(sel)

        return candidates if candidates else list(self.DEFAULT_CANDIDATE_SELECTORS)

    def evaluate_domain(self, domain_html_samples: Sequence[str]) -> Optional[str]:
        """
        Run log-space Bayesian mapping on a sample of pages from a specific domain.
        Returns the confirmed author CSS selector if posterior > 0.95 (else None).
        """
        print(f"Evaluating Domain with {len(domain_html_samples)} samples...")

        selector_stats: Dict[str, Dict[str, Any]] = {}

        for html in domain_html_samples:
            soup = parse_html(html)
            candidates = self.generate_candidate_selectors(html, soup=soup)

            for selector in candidates:
                if selector not in selector_stats:
                    prior = self.mapper.selector_prior(selector)
                    selector_stats[selector] = {
                        "n": 0,
                        "m_author": 0,
                        "prior": prior,
                        "unique_texts": set(),
                    }

                element = soup.select_one(selector)
                if element is not None and not is_boilerplate_element(element):
                    raw_text = element.get_text(" ", strip=True)
                    cleaned = strip_byline_prefix(raw_text)
                    if cleaned:
                        selector_stats[selector]["n"] += 1
                        selector_stats[selector]["unique_texts"].add(cleaned.lower())

                        if cleaned in self.known_authors or cleaned.lower() in self._known_authors_lower:
                            selector_stats[selector]["m_author"] += 1

        best_author_selector: Optional[str] = None
        highest_prob = 0.0

        for selector, stats in selector_stats.items():
            # Guard against sitewide promo banners that repeat a single identical name
            # across multiple pages (e.g. a constant "Jimmy Carter" promo link).
            if stats["n"] >= 3 and len(stats["unique_texts"]) <= 1:
                continue

            posterior = self.mapper.calculate_posterior(
                n_samples=stats["n"],
                m_matches=stats["m_author"],
                prior=stats["prior"],
            )
            print(
                f"Selector '{selector}': Matches {stats['m_author']}/{stats['n']} "
                f"-> Posterior Probability: {posterior:.4f}"
            )

            if posterior > highest_prob:
                highest_prob = posterior
                best_author_selector = selector

        if highest_prob > 0.95 and best_author_selector is not None:
            print(
                f"\n[SUCCESS] Confirmed Author Selector for Domain: "
                f"{best_author_selector} (Confidence: {highest_prob:.2%})"
            )
            return best_author_selector

        print(
            "\n[FALLBACK] No high-confidence selector found. "
            "Routing this domain to LLM fallback (e.g. Gemini 1.5 Flash)."
        )
        return None


# ==========================================
# 4. Mock Execution
# ==========================================
if __name__ == "__main__":
    # Mock Database of known authors
    known_db = {"Zadie Smith", "George Saunders", "Carmen Maria Machado"}

    # Mock HTML pages from a single literary magazine
    mock_html_samples = [
        "<html><h1 class='title'>Sea Oak</h1><div class='author-name'>George Saunders</div><div class='bio-text'>George Saunders is the author of Tenth of December.</div></html>",
        "<html><h1 class='title'>The Husband Stitch</h1><div class='author-name'>Carmen Maria Machado</div><div class='bio-text'>Carmen Maria Machado lives in Philadelphia.</div></html>",
        "<html><h1 class='title'>White Teeth (Excerpt)</h1><div class='author-name'>Zadie Smith</div><div class='bio-text'>Zadie Smith is a British novelist.</div></html>",
        # Adding a noise sample (an author not in our DB)
        "<html><h1 class='title'>Unknown Story</h1><div class='author-name'>Jane Doe</div><div class='bio-text'>Jane Doe is a new writer.</div></html>",
    ]

    harvester = LitMagHarvester(known_authors_db=known_db)
    harvester.evaluate_domain(mock_html_samples)

