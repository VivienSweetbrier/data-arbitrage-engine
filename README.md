# Unstructured Data Arbitrage Engine

## Overview
This repository contains a production-grade pipeline designed to autonomously extract, normalize, and relationalize arbitrary unstructured web data (HTML/DOM) into a strict Knowledge Graph at near-zero compute cost.

It abandons the traditional "naive LLM scraping" paradigm—which scales linearly in cost—in favor of a **Waterfall Extraction Architecture** relying on Bayesian Priors, SEO metadata hijacking, and Local LLM fallback models.

## Architecture Map

```mermaid
graph TD
    A[Autonomous Spider] -->|ETag / Jitter| B[(Raw HTML Data Lake)]
    B --> C{Extraction Engine}
    C -->|Stage 1| D[JSON-LD Trojan Horse]
    C -->|Stage 2| E[Bayesian Prior Matching]
    C -->|Stage 3| F[Local Llama 3 via Instructor]
    D --> G{Normalization Layer}
    E --> G
    F --> G
    G -->|O 1 Alias Lookup| H[Alias Cache]
    G -->|pgvector Cosine Sim| I[Semantic Match]
    H --> J[(PostgreSQL Knowledge Graph)]
    I --> J
```

## System Components

### 1. The Autonomous Spider (`spider_cron.py`)
- **HTTP Conditional Bypassing:** Utilizes `If-None-Match` (ETags) to force target servers to calculate deltas, reducing bandwidth and XML parsing compute by 99% on unchanged domains.
- **WAF Evasion:** Spoofs Chrome TLS fingerprints via `curl_cffi` and employs temporal jitter to defeat behavioral blocking (e.g., Cloudflare).
- **DOM Canary Checks:** Halts extraction pipelines automatically if target websites mutate their CSS/HTML structure, preventing silent data corruption.

### 2. The Extraction Engine (`stage4_extraction.py`)
Executes a strict waterfall to minimize LLM token expenditure:
1. **The SEO Arbitrage:** Scans for `application/ld+json`. If marketers structured data for Google, we extract it for free.
2. **Bayesian Matching:** Cross-references raw HTML text nodes against a pre-loaded local database of known priors (e.g., 18,000 Wikidata entities) to mathematically identify entities without LLMs.
3. **Local LLM Fallback (`entity_extractor.py`):** Unresolved text is routed to a local instance of Llama 3 8B. It is wrapped in the `Instructor` library to enforce strict Pydantic JSON schemas, utilizing local GPU compute to eliminate API fees entirely.

### 3. The Normalization Layer (`normalization_layer.py`)
Prevents database fragmentation (e.g., extracting "NYU" vs "New York University"):
- Uses an O(1) PostgreSQL Alias Table to instantly map known acronyms.
- Uses `sentence_transformers` and PostgreSQL `pgvector` to run semantic cosine similarity searches on unknown strings, unifying concepts that fuzzy string matching fails to correlate.

## Economic Value (The Pitch)
Traditional data extraction pipelines route raw HTML directly to OpenAI, resulting in massive token fees, hallucinated entities, and fragmented databases. 

By pushing the extraction logic down into mathematical priors and local semantic vectors, this architecture allows a company to process millions of unstructured competitor documents, market intelligence reports, or academic repositories asynchronously, deterministically, and for free.

## License

This program is free software: you can redistribute it and/or modify it under the terms of the **GNU Affero General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version**. See [`LICENSE`](./LICENSE) for the full text.
