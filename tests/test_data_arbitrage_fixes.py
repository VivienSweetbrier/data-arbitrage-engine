# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Comprehensive regression & Bridge 2 test suite for data-arbitrage-engine fixes.
"""

import asyncio
import gzip
import json
import math
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

# Ensure repo root is importable when pytest runs from any working directory
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bayesian_dom_mapper as bdm
import fetch_seed_data
import normalization_layer as nl
import production_infrastructure as pi
import sitemap_spider
import spider_cron
import stage3_ingestion
import stage4_extraction


# ============================================================================
# 1. bayesian_dom_mapper.py — Log-Space Bayes + Real DOM Candidate Selectors
# ============================================================================
def test_bayesian_posterior_large_n_no_underflow():
    """n=10000, m=1000 must return posterior 1.0000 (not 0.0000 from float64 underflow)."""
    mapper_scipy = bdm.BayesianMapper(db_coverage_estimate=0.30, false_positive_rate=0.01, use_scipy=True)
    mapper_stdlib = bdm.BayesianMapper(db_coverage_estimate=0.30, false_positive_rate=0.01, use_scipy=False)

    for prior in (0.1, 0.5, 0.8):
        p_scipy = mapper_scipy.calculate_posterior(n_samples=10000, m_matches=1000, prior=prior)
        p_stdlib = mapper_stdlib.calculate_posterior(n_samples=10000, m_matches=1000, prior=prior)
        assert math.isclose(p_scipy, 1.0, abs_tol=1e-12)
        assert math.isclose(p_stdlib, 1.0, abs_tol=1e-12)

    # Very low hit rate should cleanly return ~0.0 without NaN
    p_low_scipy = mapper_scipy.calculate_posterior(n_samples=10000, m_matches=50, prior=0.8)
    p_low_stdlib = mapper_stdlib.calculate_posterior(n_samples=10000, m_matches=50, prior=0.8)
    assert 0.0 <= p_low_scipy < 1e-12
    assert 0.0 <= p_low_stdlib < 1e-12

    # Zero samples returns prior unchanged
    assert mapper_stdlib.calculate_posterior(n_samples=0, m_matches=0, prior=0.37) == pytest.approx(0.37)

    # Exact numerical parity between scipy.logpmf and math.lgamma fallback
    for n, m in [(4, 3), (20, 6), (100, 12), (500, 25)]:
        assert mapper_scipy.calculate_posterior(n, m, 0.2) == pytest.approx(
            mapper_stdlib.calculate_posterior(n, m, 0.2), rel=1e-11, abs=1e-12
        )


def test_harvester_generate_candidate_selectors_dynamic_and_backcompat():
    harvester = bdm.LitMagHarvester(known_authors_db={"Zadie Smith", "George Saunders"})

    # Backwards compatibility when HTML is empty
    assert harvester.generate_candidate_selectors("") == [
        "h1.title",
        "div.author-name",
        "div.bio-text",
        "p.content",
    ]

    # Dynamic inspection of real DOM selectors (excluding nav/header/footer)
    html = """
    <html>
      <body>
        <header><a class="promo-link">Jimmy Carter</a></header>
        <nav><span class="nav-item">Archive</span></nav>
        <article>
          <h1 class="piece-heading">Sea Oak</h1>
          <span class="byline-writer" rel="author">By George Saunders</span>
          <p class="contributor-note">George Saunders is the author of Tenth of December.</p>
        </article>
        <footer><div class="footer-credit">Jimmy Carter</div></footer>
      </body>
    </html>
    """
    selectors = harvester.generate_candidate_selectors(html)
    assert "h1.piece-heading" in selectors
    assert 'span[rel="author"]' in selectors
    assert "span.byline-writer" in selectors
    assert "p.contributor-note" in selectors
    # Boilerplate chrome selectors must be excluded
    assert "a.promo-link" not in selectors
    assert "span.nav-item" not in selectors
    assert "div.footer-credit" not in selectors


def test_harvester_evaluate_domain_rejects_sitewide_banner():
    known = {"Jimmy Carter", "George Saunders", "Zadie Smith", "Carmen Maria Machado"}
    harvester = bdm.LitMagHarvester(known_authors_db=known)

    pages = [
        f"""
        <html><body>
          <div class="sitewide-feature">Jimmy Carter</div>
          <article>
            <h1 class="story-title">Story {i}</h1>
            <span class="article-byline">By {author}</span>
          </article>
        </body></html>
        """
        for i, author in enumerate(["George Saunders", "Zadie Smith", "Carmen Maria Machado", "Jane Doe"])
    ]
    best = harvester.evaluate_domain(pages)
    assert best == "span.article-byline"


# ============================================================================
# 2. fetch_seed_data.py — Wikidata Q-ID Regex Filter
# ============================================================================
def test_fetch_seed_data_keeps_q_names_and_drops_qids(monkeypatch):
    assert fetch_seed_data.is_valid_author_label("Quentin Crisp") is True
    assert fetch_seed_data.is_valid_author_label("Qiu Miaojin") is True
    assert fetch_seed_data.is_valid_author_label("Quincy Troupe") is True
    assert fetch_seed_data.is_valid_author_label("Q12345") is False
    assert fetch_seed_data.is_valid_author_label("Q42") is False
    assert fetch_seed_data.is_valid_author_label("http://www.wikidata.org/entity/Q12345") is False
    assert fetch_seed_data.is_valid_author_label("") is False
    assert fetch_seed_data.is_valid_author_label(None) is False

    fake_payload = {
        "results": {
            "bindings": [
                {"authorLabel": {"value": "Quentin Crisp"}},
                {"authorLabel": {"value": "Qiu Miaojin"}},
                {"authorLabel": {"value": "Q12345"}},
                {"authorLabel": {"value": "Q9"}},
                {"authorLabel": {"value": "https://www.wikidata.org/wiki/Q77"}},
                {"authorLabel": {"value": "Zadie Smith"}},
            ]
        }
    }
    mock_resp = MagicMock()
    mock_resp.json.return_value = fake_payload
    mock_resp.raise_for_status.return_value = None
    monkeypatch.setattr(fetch_seed_data.requests, "get", lambda *a, **kw: mock_resp)

    authors = set(fetch_seed_data.fetch_wikidata_authors(limit=10))
    assert authors == {"Quentin Crisp", "Qiu Miaojin", "Zadie Smith"}


# ============================================================================
# 3. stage4_extraction.py — JSON-LD, Bayesian DOM, Single Parse, bio_hash
# ============================================================================
def test_stage4_json_ld_unescape_placeholder_filter_url_match_and_bio():
    engine = stage4_extraction.ExtractionEngine(priors={"samuel jensen", "zadie smith"})

    # Multiple JSON-LD articles: sidebar unrelated article + placeholder intern + real matching article
    html = """
    <html>
      <head>
        <script type="application/ld+json">
        [
          {
            "@type": "Article",
            "url": "https://electricliterature.com/even-bad-men-need-company-in-the-night/",
            "headline": "Even Bad Men Need Company &#8211; Sidebar",
            "author": {"@type": "Person", "name": "Intern Electric Lit"}
          },
          {
            "@type": "Article",
            "url": "https://electricliterature.com/another-sidebar-story/",
            "headline": "Sidebar Piece",
            "author": {"@type": "Person", "name": "EL Assistant2"}
          },
          {
            "@type": "Article",
            "url": "https://electricliterature.com/other-unrelated-piece/",
            "headline": "Other Real Piece",
            "author": {"@type": "Person", "name": "Zadie Smith"}
          },
          {
            "@type": "Article",
            "url": "https://electricliterature.com/young-flower-by-samuel-jensen/",
            "headline": "Young Flower &#8211; An Author&#8217;s Note &amp; Essay",
            "datePublished": "2025-05-01",
            "author": {
              "@type": "Person",
              "name": "Samuel Jensen",
              "description": "Samuel Jensen lives in Iowa City &amp; is the author of Young Flower."
            }
          }
        ]
        </script>
      </head>
      <body><h1>Young Flower</h1></body>
    </html>
    """
    res = engine.try_json_ld(html, url="https://electricliterature.com/young-flower-by-samuel-jensen/")
    assert res is not None
    assert res["title"] == "Young Flower \u2013 An Author\u2019s Note & Essay"
    assert res["author"] == "Samuel Jensen"
    assert res["bio"] == "Samuel Jensen lives in Iowa City & is the author of Young Flower."

    # Placeholder authors alone must be rejected so fallback can run
    for bad_author in ("Intern Electric Lit", "EL Assistant2", "shlagha", "Our Readers"):
        assert stage4_extraction.is_placeholder_author(bad_author) is True
        bad_html = f"""
        <html><head><script type="application/ld+json">
        {{"@type": "Article", "headline": "Some Story", "author": {{"name": "{bad_author}"}}}}
        </script></head><body></body></html>
        """
        assert engine.try_json_ld(bad_html) is None

    # JSON-LD without author.description falls through to DOM bio extraction
    html_dom_bio = """
    <html>
      <head>
        <script type="application/ld+json">
        {
          "@type": "BlogPosting",
          "headline": "White Teeth &amp; Reflections",
          "author": {"@type": "Person", "name": "Zadie Smith"}
        }
        </script>
      </head>
      <body>
        <nav>Skip to main content Poetry Foundation Zadie Smith is a menu item lives in header</nav>
        <main>
          <div class="author-bio">
            <p><span>Zadie Smith</span> <em>is a</em> British novelist who lives in London and is the author of White Teeth.</p>
          </div>
        </main>
      </body>
    </html>
    """
    res2 = engine.try_json_ld(html_dom_bio)
    assert res2 is not None
    assert res2["title"] == "White Teeth & Reflections"
    assert res2["author"] == "Zadie Smith"
    assert res2["bio"] is not None
    assert "Skip to main content" not in res2["bio"]
    assert "Zadie Smith is a British novelist" in res2["bio"]


def test_stage4_bayesian_dom_shelby_banner_nav_and_single_parse(monkeypatch):
    priors = {"jimmy carter", "shelby foote", "annie finch"}
    engine = stage4_extraction.ExtractionEngine(priors=priors)

    html = """
    <html>
      <body>
        <header class="site-header">
          <a href="/feature/jimmy-carter">Jimmy Carter</a>
        </header>
        <nav class="main-nav">
          Skip to main content Poetry Foundation Homepage Shelby Foote lives in menu nav bar text longer than fifty characters
        </nav>
        <div class="promo-banner">
          <span>Jimmy Carter</span>
        </div>
        <main>
          <article>
            <h1>Shiloh &amp; Memory</h1>
            <span class="author-byline">Written by Shelby Foote</span>
            <div class="page-wrapper">
              <div class="author-bio-box">
                <p><span>Shelby Foote</span><em>lives in</em> Memphis and is the author of Shiloh and The Civil War.</p>
              </div>
            </div>
          </article>
        </main>
        <footer>
          <p>Copyright Georgia Review featuring Jimmy Carter and Shelby Foote lives in footer archive.</p>
        </footer>
      </body>
    </html>
    """

    parse_calls = 0
    real_parse = stage4_extraction.parse_html

    def counting_parse(raw):
        nonlocal parse_calls
        parse_calls += 1
        return real_parse(raw)

    monkeypatch.setattr(stage4_extraction, "parse_html", counting_parse)

    extracted, strategy = engine.extract_document(html, url="https://thegeorgiareview.com/shiloh/")
    assert strategy == "bayesian"
    assert parse_calls == 1  # Parsed ONCE even when JSON-LD misses and falls back to DOM!
    assert extracted is not None
    assert extracted["author"] == "Shelby Foote"  # "Shelby" NOT corrupted into "Shel"
    assert extracted["title"] == "Shiloh & Memory"
    assert extracted["bio"] is not None
    assert "Skip to main content" not in extracted["bio"]
    assert "Shelby Foote lives in Memphis" in extracted["bio"]  # Spaces preserved across inline tags!


def test_stage4_bio_hash_unambiguous_delimiter():
    h1 = stage4_extraction.Author(name="A", bio_raw="BC").bio_hash
    h2 = stage4_extraction.Author(name="AB", bio_raw="C").bio_hash
    h_none = stage4_extraction.Author(name="Jane", bio_raw=None).bio_hash
    h_str_none = stage4_extraction.Author(name="Jane", bio_raw="None").bio_hash

    assert h1 != h2
    assert h_none != h_str_none
    # Must match production_infrastructure.compute_bio_hash identically
    assert h1 == pi.compute_bio_hash("A", "BC")


# ============================================================================
# 4a. stage3_ingestion.py — WAL, Pooled Conn, Domain Lock, Retry vs 404, Atomic
# ============================================================================
def test_stage3_wal_pooled_conn_domain_lock_retry_and_atomic(tmp_path):
    db_path = tmp_path / "lake.sqlite"
    with stage3_ingestion.DataLake(db_path=db_path) as lake:
        # Verify WAL mode & busy_timeout on single pooled connection
        mode = lake._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        timeout = lake._conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert int(timeout) == 30000

        conn_id_before = id(lake._conn)
        lake.save("https://example.com/old-timeout", "example.com", "", 0)
        lake.save("https://example.com/old-503", "example.com", "", 503)
        assert id(lake._conn) == conn_id_before  # Reused pooled connection

        # Prior transient rows must NOT block re-fetching
        assert lake.is_cached("https://example.com/old-timeout") is False
        assert lake.is_cached("https://example.com/old-503") is False

        # ON CONFLICT(url) DO UPDATE replaces prior transient rows when 200 succeeds
        lake.save("https://example.com/old-timeout", "example.com", "<html>ok</html>", 200)
        assert lake.is_cached("https://example.com/old-timeout") is True
        assert lake.get_status("https://example.com/old-timeout") == 200

        # Async test: transient 429/503 retry, permanent 404 no-retry, persistent 503 not blacklisted, per-domain lock
        async def _run_async_checks():
            attempts = {}
            in_flight_per_domain = {}
            max_concurrency_per_domain = {}

            class FakeSession:
                async def get(self, url, **kwargs):
                    from urllib.parse import urlparse

                    dom = urlparse(url).netloc
                    in_flight_per_domain[dom] = in_flight_per_domain.get(dom, 0) + 1
                    max_concurrency_per_domain[dom] = max(
                        max_concurrency_per_domain.get(dom, 0),
                        in_flight_per_domain[dom],
                    )
                    try:
                        await asyncio.sleep(0.02)
                        attempts[url] = attempts.get(url, 0) + 1
                        if url.endswith("/flaky-429"):
                            if attempts[url] < 3:
                                return SimpleNamespace(status_code=429, text="rate limited")
                            return SimpleNamespace(status_code=200, text="<html>recovered</html>")
                        if url.endswith("/always-503"):
                            return SimpleNamespace(status_code=503, text="service unavailable")
                        if url.endswith("/timeout"):
                            raise TimeoutError("simulated timeout")
                        if url.endswith("/missing-404"):
                            return SimpleNamespace(status_code=404, text="not found")
                        return SimpleNamespace(status_code=200, text="<html>ok</html>")
                    finally:
                        in_flight_per_domain[dom] -= 1

            session = FakeSession()
            sem = asyncio.Semaphore(10)
            domain_locks = {}

            urls = [
                "https://same.example.org/p1",
                "https://same.example.org/p2",
                "https://same.example.org/p3",
                "https://retry.example.org/flaky-429",
                "https://retry.example.org/always-503",
                "https://retry.example.org/timeout",
                "https://perm.example.org/missing-404",
            ]
            await asyncio.gather(*[
                stage3_ingestion.fetch_url(
                    session,
                    u,
                    lake,
                    sem,
                    domain_locks=domain_locks,
                    max_retries=2,
                    base_backoff=0.001,
                    request_delay=0.0,
                )
                for u in urls
            ])

            # Per-domain lock guarantees max concurrency == 1 per domain
            assert max_concurrency_per_domain["same.example.org"] == 1
            assert max_concurrency_per_domain["retry.example.org"] == 1

            # Flaky 429 retried and eventually cached as 200
            assert attempts["https://retry.example.org/flaky-429"] == 3
            assert lake.get_status("https://retry.example.org/flaky-429") == 200
            assert lake.is_cached("https://retry.example.org/flaky-429") is True

            # Persistent 503 & Timeout retried and NOT permanently blacklisted as status_code=0
            assert attempts["https://retry.example.org/always-503"] == 3
            assert lake.get_status("https://retry.example.org/always-503") is None
            assert lake.is_cached("https://retry.example.org/always-503") is False

            assert attempts["https://retry.example.org/timeout"] == 3
            assert lake.get_status("https://retry.example.org/timeout") is None
            assert lake.is_cached("https://retry.example.org/timeout") is False

            # Permanent 404 NOT retried and cached immediately
            assert attempts["https://perm.example.org/missing-404"] == 1
            assert lake.get_status("https://perm.example.org/missing-404") == 404
            assert lake.is_cached("https://perm.example.org/missing-404") is True

        asyncio.run(_run_async_checks())

    # Atomic write helper: clean replacement & zero leftover .tmp.* artifacts
    target = tmp_path / "snapshots" / "out.json"
    stage3_ingestion.atomic_write_text(target, '{"ok": 1}')
    assert target.read_text(encoding="utf-8") == '{"ok": 1}'
    stage3_ingestion.atomic_write_text(target, '{"ok": 2}')
    assert target.read_text(encoding="utf-8") == '{"ok": 2}'
    leftovers = list(target.parent.glob("*.tmp.*"))
    assert leftovers == []


def test_stage4_domain_selector_wiring_end_to_end():
    priors = {"jimmy carter", "zadie smith", "george saunders", "carmen maria machado"}
    engine = stage4_extraction.ExtractionEngine(priors=priors)
    samples = [
        f"""
        <html><body>
          <header><a class="promo">Jimmy Carter</a></header>
          <div class="sidebar-spotlight">Jimmy Carter</div>
          <article>
            <h1>Piece {i}</h1>
            <span class="byline-name">By {author}</span>
            <p>{author} lives in Brooklyn and is the author of several books.</p>
          </article>
        </body></html>
        """
        for i, author in enumerate(["Zadie Smith", "George Saunders", "Carmen Maria Machado", "Brand New Writer"])
    ]
    sel = engine.learn_domain_selector("litmag.example.org", samples)
    assert sel == "span.byline-name"
    # Even an author NOT in Wikidata priors is extracted cleanly via the learned selector!
    extracted, strategy = engine.extract_document(samples[3], domain="litmag.example.org")
    assert strategy == "bayesian"
    assert extracted is not None
    assert extracted["author"] == "Brand New Writer"
    assert "Brooklyn" in (extracted["bio"] or "")


# ============================================================================
# 4b. spider_cron.py — WAL Cache, Real Interval (No next_run=3), Real Canary
# ============================================================================
def test_spider_cron_wal_interval_and_dom_canary(tmp_path):
    cache_path = tmp_path / "spider_cache.sqlite"
    spider = spider_cron.ContinuousSpider(cache_path=cache_path)
    try:
        # SQLite WAL + pooled connection
        mode = spider.cache._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        spider.cache.update_headers(
            "https://example.org/feed",
            {"ETag": '"v1"', "Last-Modified": "Wed, 21 Oct 2025 07:28:00 GMT"},
        )
        hdrs = spider.cache.get_headers("https://example.org/feed")
        assert hdrs == {
            "If-None-Match": '"v1"',
            "If-Modified-Since": "Wed, 21 Oct 2025 07:28:00 GMT",
        }

        # Scheduled interval MUST be 20-28h (72000-100800s), NEVER leftover next_run = 3!
        for _ in range(25):
            interval = spider.compute_next_run_interval()
            assert 20 * 3600 <= interval <= 28 * 3600
            assert interval != 3

        # Real DOM canary structural checks
        good_html = """
        <html><body>
          <article>
            <h1>White Teeth</h1>
            <div class="author-name">Zadie Smith</div>
            <p>This is a full literary excerpt with plenty of real text for canary validation.</p>
          </article>
        </body></html>
        """
        broken_html = "<html><body><nav>Blocked 403</nav></body></html>"

        assert asyncio.run(
            spider.run_dom_canary(
                "example.org",
                html=good_html,
                expected_author="Zadie Smith",
                expected_selector="div.author-name",
            )
        ) is True

        assert asyncio.run(
            spider.run_dom_canary(
                "example.org",
                html=broken_html,
                expected_author="Zadie Smith",
                expected_selector="div.author-name",
            )
        ) is False

        assert asyncio.run(spider.run_dom_canary("example.org", html="")) is False
        assert asyncio.run(spider.run_dom_canary("example.org", html=broken_html)) is False
    finally:
        spider.close()

    # Configurable interval & finite max_cycles in scheduled_crawl
    fast_spider = spider_cron.ContinuousSpider(
        cache_path=tmp_path / "fast_cache.sqlite",
        base_wait_seconds=0.001,
        jitter_seconds=0.0,
        max_cycles=2,
    )
    try:
        seen_headers = []

        class FakeCronSession:
            async def get(self, url, headers=None, **kwargs):
                seen_headers.append(dict(headers or {}))
                if len(seen_headers) == 1:
                    return SimpleNamespace(status_code=200, content=b"<xml/>", headers={"ETag": '"etag-1"'})
                return SimpleNamespace(status_code=304, content=b"", headers={})

        target = {
            "domain": "example.org",
            "endpoint": "https://example.org/sitemap.xml",
            "canary_html": "<html><body><article><h1>OK</h1><p>Valid long literary content body text here.</p></article></body></html>",
        }
        asyncio.run(fast_spider.scheduled_crawl(target, session=FakeCronSession()))
        assert len(seen_headers) == 2
        assert seen_headers[0] == {}
        assert seen_headers[1] == {"If-None-Match": '"etag-1"'}
    finally:
        fast_spider.close()


# ============================================================================
# 4c. sitemap_spider.py — Cycle Detection & Max Depth Guard
# ============================================================================
def test_sitemap_spider_cycle_detection_and_max_depth():
    cyclic_xml = {
        "https://litmag.test/sitemap.xml": """<?xml version="1.0" encoding="UTF-8"?>
            <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <sitemap><loc>https://litmag.test/sitemap-b.xml</loc></sitemap>
              <sitemap><loc>https://litmag.test/sitemap.xml</loc></sitemap>
            </sitemapindex>""",
        "https://litmag.test/sitemap-b.xml": """<?xml version="1.0" encoding="UTF-8"?>
            <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <sitemap><loc>https://litmag.test/sitemap.xml</loc></sitemap>
              <sitemap><loc>https://litmag.test/posts.xml</loc></sitemap>
            </sitemapindex>""",
        "https://litmag.test/posts.xml": """<?xml version="1.0" encoding="UTF-8"?>
            <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <url><loc>https://litmag.test/story-1</loc></url>
              <url><loc>https://litmag.test/author/ignored</loc></url>
            </urlset>""",
    }

    fetched_counts = {}

    class FakeSession:
        async def get(self, url, **kwargs):
            fetched_counts[url] = fetched_counts.get(url, 0) + 1
            if url in cyclic_xml:
                return SimpleNamespace(status_code=200, text=cyclic_xml[url])
            return SimpleNamespace(status_code=404, text="")

    spider = sitemap_spider.ArmoredXMLSpider(max_concurrent=4, max_depth=5)
    urls = asyncio.run(spider.crawl_domain("https://litmag.test/", session=FakeSession()))

    assert urls == ["https://litmag.test/story-1"]
    # Each sitemap fetched at most once despite A -> B -> A and A -> A cycles!
    assert fetched_counts["https://litmag.test/sitemap.xml"] == 1
    assert fetched_counts["https://litmag.test/sitemap-b.xml"] == 1
    assert fetched_counts["https://litmag.test/posts.xml"] == 1

    # Verify max_depth guard stops overly deep non-cyclic chains
    deep_xml = {
        f"https://deep.test/s{i}.xml": (
            f'<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            f"<sitemap><loc>https://deep.test/s{i + 1}.xml</loc></sitemap></sitemapindex>"
        )
        for i in range(10)
    }
    deep_xml["https://deep.test/s10.xml"] = (
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        "<url><loc>https://deep.test/too-deep</loc></url></urlset>"
    )

    class DeepSession:
        async def get(self, url, **kwargs):
            return SimpleNamespace(status_code=200, text=deep_xml.get(url, ""))

    shallow_spider = sitemap_spider.ArmoredXMLSpider(max_depth=3)
    discovered = set()
    asyncio.run(shallow_spider._parse_sitemap(DeepSession(), "https://deep.test/s0.xml", discovered))
    assert discovered == set()


# ============================================================================
# 4d. production_infrastructure.py — S3 Key Without s3:// & Delimited bio_hash
# ============================================================================
def test_production_infrastructure_s3_key_and_bio_hash():
    recorded_puts = []

    class FakeS3Client:
        async def put_object(self, **kwargs):
            recorded_puts.append(kwargs)

    mgr = pi.InfrastructureManager(s3_bucket="my-litmag-bucket", s3_client=FakeS3Client())
    key = mgr._get_deterministic_s3_key("abcdef123456")
    uri = mgr._get_deterministic_s3_path("abcdef123456")

    assert key == "raw_html/ab/abcdef123456.html.gz"
    assert not key.startswith("s3://")
    assert uri == "s3://my-litmag-bucket/raw_html/ab/abcdef123456.html.gz"

    result = asyncio.run(
        mgr.ingest_piece(
            url="https://theparisreview.org/zadie",
            domain="theparisreview.org",
            raw_html="<html><body>Zadie Smith</body></html>",
            extracted_ontology={
                "title": "White Teeth",
                "content_type": "story",
                "author": {"name": "Zadie Smith", "bio_raw": "British novelist."},
            },
        )
    )
    assert len(recorded_puts) == 1
    put_call = recorded_puts[0]
    assert put_call["Bucket"] == "my-litmag-bucket"
    assert put_call["Key"] == result["s3_key"]
    assert not put_call["Key"].startswith("s3://")
    assert gzip.decompress(put_call["Body"]).decode("utf-8") == "<html><body>Zadie Smith</body></html>"

    # Unambiguous delimiter in bio_hash prevents boundary collisions
    assert pi.compute_bio_hash("A", "BC") != pi.compute_bio_hash("AB", "C")
    assert result["author_hash"] == pi.compute_bio_hash("Zadie Smith", "British novelist.")


# ============================================================================
# 5. Bridge 2: normalization_layer.py — 384-D Pure-NumPy Cone Debiasing
# ============================================================================
def test_normalization_layer_384d_cone_debias_and_engine_wiring():
    assert "torch" not in sys.modules  # Pure-NumPy path requires zero PyTorch!

    rng = np.random.default_rng(42)
    n_samples, dim = 64, 384

    # Construct a strongly anisotropic 384-D cone (mean offset + 2 dominant PCs)
    mean_dir = rng.standard_normal(dim)
    mean_dir /= np.linalg.norm(mean_dir)
    pc1 = rng.standard_normal(dim)
    pc1 -= np.dot(pc1, mean_dir) * mean_dir
    pc1 /= np.linalg.norm(pc1)
    pc2 = rng.standard_normal(dim)
    pc2 -= np.dot(pc2, mean_dir) * mean_dir + np.dot(pc2, pc1) * pc1
    pc2 /= np.linalg.norm(pc2)

    raw_embs = (
        6.0 * mean_dir[None, :]
        + rng.normal(0.0, 2.0, size=(n_samples, 1)) * pc1[None, :]
        + rng.normal(0.0, 1.2, size=(n_samples, 1)) * pc2[None, :]
        + rng.normal(0.0, 0.08, size=(n_samples, dim))
    )
    # Normalize raw embeddings onto sphere like sentence-transformers output
    raw_embs = raw_embs / np.linalg.norm(raw_embs, axis=-1, keepdims=True)

    debiased, stats = nl.debias_anisotropic_cone(raw_embs, num_pcs=2, power_iter_steps=16)

    assert debiased.shape == (n_samples, dim)
    assert stats["backend"] == "numpy"
    assert stats["dim"] == 384
    assert stats["num_pcs"] == 2

    # 1. Unit-norm output on S^383
    norms = np.linalg.norm(debiased, axis=-1)
    assert np.max(np.abs(norms - 1.0)) < 1e-10

    # 2. Anisotropic cone collapsed -> mean~0 & off-diagonal cosine sharply reduced
    assert stats["raw_mean_cosine"] > 0.75
    assert stats["debiased_mean_cosine"] < 0.10
    assert np.linalg.norm(np.mean(debiased, axis=0)) < 0.20

    # Centered + top-k projected embeddings before normalization have mean == 0 exactly
    v_k = stats["V_k"]
    x_proj = (raw_embs - stats["mu"][None, :]) - ((raw_embs - stats["mu"][None, :]) @ v_k.T) @ v_k
    assert np.linalg.norm(np.mean(x_proj, axis=0)) < 1e-12

    # 3. Top-2 PCs V_k are orthonormal and removed from debiased vectors
    assert v_k.shape == (2, dim)
    assert np.allclose(v_k @ v_k.T, np.eye(2), atol=1e-10)
    assert np.max(np.abs(debiased @ v_k.T)) < 1e-10

    # 4. Persisted-stats query transform (including JSON round-trip) matches batch output exactly
    serialized = json.loads(json.dumps(nl.serialize_cone_debias_stats(stats)))
    restored = nl.deserialize_cone_debias_stats(serialized)
    q_single, _ = nl.debias_anisotropic_cone(raw_embs[7], stats=restored)
    assert q_single.shape == (dim,)
    assert np.allclose(q_single, debiased[7], atol=1e-12)
    assert np.isclose(np.linalg.norm(q_single), 1.0, atol=1e-12)

    # 5. Wire into NormalizationEngine end-to-end
    engine = nl.NormalizationEngine(similarity_threshold=0.90, num_pcs=2, power_iter_steps=16)
    engine.fit_cone_debias(raw_embs)
    engine.register_canonical_entity(
        entity_id="uuid-iowa",
        entity_type="institution",
        canonical_name="Iowa Writers' Workshop",
        embedding=raw_embs[0],
    )
    engine.register_canonical_entity(
        entity_id="uuid-columbia",
        entity_type="institution",
        canonical_name="Columbia MFA",
        embedding=raw_embs[1],
    )

    # Near-identical query to entity 0 resolves in Stage 2 and gets cached in Stage 1
    query_near = raw_embs[0] + rng.normal(0.0, 0.005, size=dim)
    matched = asyncio.run(engine.normalize_entity("Iowa MFA", "institution", embedding=query_near))
    assert matched == "uuid-iowa"
    # Second call hits Stage 1 alias cache even without an embedding
    assert asyncio.run(engine.normalize_entity("Iowa MFA", "institution")) == "uuid-iowa"

    # Unrelated orthogonal query routes to Stage 3 quarantine
    unrelated = raw_embs[20]
    missed = asyncio.run(engine.normalize_entity("Unknown Institute", "institution", embedding=unrelated))
    assert missed is None
    assert engine._quarantine["Unknown Institute"]["occurrences"] == 1
