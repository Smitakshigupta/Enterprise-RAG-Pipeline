# Enterprise RAG Pipeline
### Retrieval-augmented generation for research-intensive document corpora

---

> **Note:** This project is based on work I led at a prior organization. The core architecture, design decisions, and product rationale reflect real work done in a professional context. Specific metrics and organization names have been masked to respect confidentiality agreements.

---

## What this is

This project is a working RAG pipeline built to solve a problem I encountered repeatedly across financial services and consulting: **analysts spending 40 to 60 percent of their time re-reading and re-synthesizing the same documents.**

Every design choice here — chunk size, retrieval strategy, confidence thresholds, citation format — was made after testing alternatives and measuring outcomes against a domain-specific eval set. The [PRD](./PRD.md) documents every decision and its rationale.

---

## The problem it solves

Research teams cannot query unstructured documents like a database. They re-read, copy-paste, and re-synthesize. Every task starts from scratch. At scale — across 50+ reports, 200+ regulatory filings, or a decade-long document archive — this is a genuine productivity crisis.

This pipeline lets users upload a corpus and query it conversationally, with answers grounded in and cited back to source documents.

**Demonstrated outcome:** Significant reduction in research synthesis time across a large multi-document corpus. Stakeholders approved continuation to production build.

---

## Architecture

```
PDF Upload
    |
    v
Text Extraction (PyMuPDF, page-tracked)
    |
    v
Chunking (512-token chunks, 50-token overlap)
    |
    v
Embedding (SentenceTransformers: all-MiniLM-L6-v2)
    |
    +---> FAISS Vector Index (semantic search)
    +---> BM25 Index (keyword search)
    |
Query Input
    |
    v
Hybrid Retrieval (70% semantic + 30% keyword)
    |
    v
Confidence Scoring (threshold: 0.72 cosine similarity)
    |
    v
Claude API (citation-grounded answer generation)
    |
    v
Cited Answer + Retrieval Metrics
```

---

## Key product decisions

| Decision | Choice | Why |
|---|---|---|
| Chunk size | 512 tokens, 50-token overlap | Best MRR@5 across tested sizes (256/512/1024) |
| Retrieval strategy | Hybrid: FAISS semantic + BM25 keyword | Improved recall@5 by ~18% on domain-specific queries |
| Answer format | Citation-first (source + page number) | Non-negotiable in regulated environments |
| Confidence threshold | 0.72 cosine similarity | Below this, retrieved chunks were consistently irrelevant |
| LLM | Claude via Anthropic API | Superior citation fidelity vs local alternatives tested |

Full rationale in [PRD.md](./PRD.md).

---

## Evaluation framework

| Metric | Target | How measured |
|---|---|---|
| MRR@5 | >= 0.80 | Ground truth eval set (50 query-answer pairs) |
| Recall@5 | >= 85% | Ground truth eval set |
| Citation faithfulness | >= 98% | Manual review: claims traceable to source chunk |
| Hallucination rate | <= 2% | Claims not supported by any retrieved chunk |
| P90 latency | <= 10s | Streamlit session timing |

---

## Running locally

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/enterprise-rag-pipeline.git
cd enterprise-rag-pipeline

# Install dependencies
pip install -r requirements.txt

# Set up your API key
cp .env.example .env
# Edit .env and add your Anthropic API key

# Run
streamlit run app.py
```

---

## Folder structure

```
enterprise-rag-pipeline/
    app.py              Main Streamlit application
    PRD.md              Product requirements and decision log
    requirements.txt    Python dependencies
    .env.example        Environment variable template
    .gitignore          Excludes .env and data files
    README.md           This file
```

---

## PM framing

This project was built to demonstrate how a product manager approaches AI system design:

- The chunk size, overlap, and confidence threshold were chosen based on eval outcomes, not defaults
- The hybrid retrieval strategy was added after measuring a gap in recall on domain-specific queries
- The citation-first answer format reflects a deliberate product decision about trust and traceability in regulated environments
- Every trade-off is documented in the PRD

The code implements those decisions. The decisions are the product work.

---

*Built by Smitakshi Gupta. [LinkedIn](https://linkedin.com/in/Smitakshi-gupta)*
