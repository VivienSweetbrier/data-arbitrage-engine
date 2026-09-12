import math
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from scipy.stats import binom # type: ignore
from bs4 import BeautifulSoup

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
    def __init__(self, db_coverage_estimate: float = 0.3, false_positive_rate: float = 0.01):
        """
        db_coverage_estimate (p_true): If a tag IS the author tag, what % of those 
                                       authors do we expect to already have in our DB?
        false_positive_rate (p_false): If a tag IS NOT the author tag, what is the 
                                       chance it accidentally matches a name in our DB?
        """
        self.p_true = db_coverage_estimate
        self.p_false = false_positive_rate

    def calculate_posterior(self, n_samples: int, m_matches: int, prior: float) -> float:
        """
        Calculates P(H | E) using Bayes Theorem and Binomial PMF.
        """
        if n_samples == 0:
            return prior

        # P(E | H): Likelihood of M matches out of N, given it IS the right tag
        likelihood_if_true = binom.pmf(m_matches, n_samples, self.p_true)
        
        # P(E | ~H): Likelihood of M matches out of N, given it is NOT the right tag
        likelihood_if_false = binom.pmf(m_matches, n_samples, self.p_false)

        # Bayes Theorem
        numerator = likelihood_if_true * prior
        denominator = (likelihood_if_true * prior) + (likelihood_if_false * (1 - prior))
        
        if denominator == 0:
            return 0.0
            
        return numerator / denominator

    def calculate_bio_evidence(self, text: str, known_author_name: str) -> bool:
        """
        Since we don't have a DB of full bios, we use semantic heuristics as our 'Evidence'
        for the Bio field.
        """
        text_lower = text.lower()
        if len(text) < 50 or len(text) > 1500:
            return False
            
        bio_markers = ["lives in", "author of", "published in", "mfa", "currently", "her work", "his work", "their work"]
        has_marker = any(marker in text_lower for marker in bio_markers)
        has_author_name = known_author_name.split()[-1].lower() in text_lower # Check for last name
        
        return has_marker and has_author_name

# ==========================================
# 3. The Extraction Pipeline
# ==========================================
class LitMagHarvester:
    def __init__(self, known_authors_db: set):
        self.known_authors = known_authors_db
        self.mapper = BayesianMapper()
        
    def generate_candidate_selectors(self, html: str) -> List[str]:
        """Simplified: In reality, you'd extract common structural paths (e.g. 'div.byline')"""
        soup = BeautifulSoup(html, 'html.parser')
        # Just returning a few mocks for demonstration
        return ["h1.title", "div.author-name", "div.bio-text", "p.content"]

    def evaluate_domain(self, domain_html_samples: List[str]):
        """
        Run the Bayesian mapping on a sample of pages from a specific domain.
        """
        print(f"Evaluating Domain with {len(domain_html_samples)} samples...")
        
        # Track statistics for each CSS selector across the sample
        selector_stats = {} 

        for html in domain_html_samples:
            soup = BeautifulSoup(html, 'html.parser')
            candidates = self.generate_candidate_selectors(html)
            
            for selector in candidates:
                if selector not in selector_stats:
                    # Initialize with a weak Prior based on class names
                    prior = 0.8 if "author" in selector else 0.1
                    selector_stats[selector] = {"n": 0, "m_author": 0, "prior": prior}
                
                element = soup.select_one(selector)
                if element and element.text:
                    text = element.text.strip()
                    selector_stats[selector]["n"] += 1
                    
                    # Check our Evidence condition: Is it in our DB?
                    if text in self.known_authors:
                        selector_stats[selector]["m_author"] += 1

        # Calculate Posteriors
        best_author_selector = None
        highest_prob = 0.0

        for selector, stats in selector_stats.items():
            posterior = self.mapper.calculate_posterior(
                n_samples=stats["n"], 
                m_matches=stats["m_author"], 
                prior=stats["prior"]
            )
            print(f"Selector '{selector}': Matches {stats['m_author']}/{stats['n']} -> Posterior Probability: {posterior:.4f}")
            
            if posterior > highest_prob:
                highest_prob = posterior
                best_author_selector = selector

        if highest_prob > 0.95:
            print(f"\n[SUCCESS] Confirmed Author Selector for Domain: {best_author_selector} (Confidence: {highest_prob:.2%})")
            # You would now save this mapping (Domain -> Selector) to a DB.
            # Then run `BeautifulSoup(html).select(best_author_selector)` on the remaining 10,000 pages for pennies.
        else:
            print("\n[FALLBACK] No high-confidence selector found. Routing this domain to LLM fallback (e.g. Gemini 1.5 Flash).")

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
